"""One look for the finished tables: reads tables/*.tex, writes tables_color/*.tex. No number is changed (checked for every table).
Grey head, rows alternately white and light grey, group titles slightly darker, light blue rows for the method or main result, best values bold and blue.
RULES says what "best" means in each table; it follows the numbers and not the method, so a competitor is marked if it is ahead. usage: style_tables.py [folder that contains tables/]"""
import os, re, sys, glob
RULES = {'P': {'datasets': [('row', (12, 13), max)], 'methods': [('col', 2, max), ('col', 3, max), ('col', 4, max), ('col', 5, max), ('col', 6, max), ('col', 7, max), ('col', 8, max), ('col', 9, max), ('col', 10, max)], 'newdata': [('row', (3, 4, 5), max), ('row', (6, 7, 8), max)], 'sensitivity': [('row', (7, 8), max)], 'ensemble': [('col', 2, max), ('col', 3, max), ('col', 4, max), ('col', 5, max), ('col', 6, max)], 'predict': [('col', 1, max), ('col', 2, max), ('col', 3, max), ('col', 4, max)], 'scaling': [('row', (7, 8, 9), min), ('row', (10, 11, 12), min)], 'score': [('row', (10, 11, 12), max)]}}
OUT = {'P': 'data sets'}      # rows that take no part in a column comparison
SKIP = {('P', 'predict', 1)}      # blocks without a comparison
OURS = {'P': 'Certified|Same length, largest radius|radius$'}
OURSCELL = {}
RULE = re.compile(r'\s*(\\(?:toprule|midrule|bottomrule)(?![a-z])|\\cmidrule(?:\([a-z]*\))?\{[\d-]+\}|\\addlinespace(?:\[[^\]]*\])?)')
def val(s):
    if '^' in s: return None
    s = s.replace('$-$', '-').replace('{,}', '').replace(',', '').replace('$', '').replace('\\%', '').strip(); m = re.match(r'[+-]?(\d+\.?\d*|\.\d+)', s); return float(m[0]) if m else None
def mark(c):
    m = re.match(r'(\s*)((?:\$-\$|[+-])?(?:\d[\d,{}]*\.?\d*|\.\d+))(.*)$', c, re.S); return f'{m[1]}\\best{{{m[2]}}}{m[3]}' if m else c
def table(t, name, s):
    m = re.search(r'(\\begin\{tabular\}(?:\[t\])?\{(?:[^{}]|\{[^{}]*\})*\})(.*?)(\\end\{tabular\})', s, re.S); pre, body, post = s[:m.start()] + m[1], m[2], m[3]
    P = re.split(r'\\\\(?:\[[^\]]*\])?', body); rows, head, block = [], True, -1
    for p in P:
        rl = []
        while (r := RULE.match(p)): rl.append(r[1]); p = p[r.end():]
        if '\\midrule' in rl: head = False; block += 1
        rows.append(dict(rules=rl, text=p.strip(), head=head, block=block))
    last = rows.pop() if not rows[-1]['text'] else dict(rules=[], text='')
    group = 0; z = 0; R = []
    for r in rows:
        r['cells'] = re.split(r'(?<!\\)&', r['text']); r['title'] = not r['head'] and len(r['cells']) == 1 and r['text'].startswith('\\multicolumn')
        if r['title']: z = 0; group += 1
        r['group'] = (group, r['block']); r['kind'] = 'tabhead' if r['head'] else 'tabref' if r['title'] else None
        if not r['head'] and not r['title']:
            lab = r['cells'][0].strip(); j, pat = OURSCELL.get((t, name), (0, OURS[t])); ours = re.match(pat, r['cells'][j].strip()) if len(r['cells']) > j else None
            z += 1; r['kind'] = 'tabours' if ours else 'tabzebra' if z % 2 == 0 else None; r['out'] = bool(OUT[t] and re.match(OUT[t], lab + ' '))
    D = [r for r in rows if not r['head'] and not r['title'] and not any('\\multicolumn' in c for c in r['cells'])]; hit = set()
    for kind, c, f in RULES[t].get(name, []):
        if kind == 'row':
            for i, r in enumerate(D):
                v = {k: val(r['cells'][k]) for k in c if k < len(r['cells'])}; v = {k: x for k, x in v.items() if x is not None}; g = (min if r['cells'][0].strip().startswith('largest') else f)
                if len(set(v.values())) > 1: hit |= {(i, k) for k, x in v.items() if x == g(v.values())}
        elif kind == 'near': hit |= {(i, c) for i, r in enumerate(D) if (x := val(r['cells'][c])) is not None and abs(x - f) <= .02}
        elif kind == 'le': hit |= {(i, c) for i, r in enumerate(D) if (x := val(r['cells'][c])) is not None and x <= f}
        else:
            byblock = True
            for g in sorted({r['group'] if byblock else 0 for r in D}, key=str):
                if byblock and (t, name, g[1]) in SKIP or name == 'predict' and g[0] == 2: continue
                v = {i: val(r['cells'][c]) for i, r in enumerate(D) if (not byblock or r['group'] == g) and not r['out'] and c < len(r['cells']) and not (name == 'ncal' and 'snoozed' in r['cells'][0])}; v = {i: x for i, x in v.items() if x is not None}
                if len(set(v.values())) > 1: hit |= {(i, c) for i, x in v.items() if x == f(v.values())}
    for i, k in hit: D[i]['cells'][k] = mark(D[i]['cells'][k])
    out = [pre]
    for r in rows: out.append(''.join(r['rules']) + ('\n' if r['rules'] else '') + (f"\\rowcolor{{{r['kind']}}}" if r['kind'] else '') + '&'.join(r['cells']) + '\\\\')
    n = '\n'.join(out) + '\n' + ''.join(last['rules']) + '\n' + post + s[m.end():]
    return '{\\tabstyle\n' + n.strip('\n') + '}%\n', len(hit)
def plain(s): return re.sub(r'\s+', '', re.sub(r'\\\\\[[^\]]*\]', r'\\\\', re.sub(r'\\best\{((?:[^{}]|\{[^{}]*\})*)\}', r'\1', re.sub(r'\\rowcolor\{\w+\}', '', s)))).replace('{\\tabstyle', '', 1)
if __name__ == '__main__':
    d = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'); t = 'P'; o = os.path.join(d, 'tables_color'); os.makedirs(o, exist_ok=True); L = []
    for f in sorted(glob.glob(os.path.join(d, 'tables', '*.tex'))):
        n = os.path.basename(f)[:-4]; s = open(f, encoding='utf8').read(); c, h = table(t, n, s); a, b = plain(c), re.sub(r'\s+', '', re.sub(r'\\\\\[[^\]]*\]', r'\\\\', s)) + '}%'; assert a == b, n
        open(os.path.join(o, n + '.tex'), 'w', encoding='utf8', newline='\n').write(c); L.append(n)
    print(len(L), 'tables, contents unchanged')
