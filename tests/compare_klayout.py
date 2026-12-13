"""Compares exact cross sections with KLayout on every layout in samples/.

Run from the repository root after `cargo build --release`. Needs a Docker container
that has the klayout Python module; set CONTAINER if its name differs.
"""
import json,os,subprocess,sys
L=os.path.abspath('target/release/lithoview.exe'); N=os.environ.get('CONTAINER','iic-osic-tools_xserver')
os.makedirs('out',exist_ok=True)
def run(*a): return subprocess.run(a,check=True,capture_output=True,text=True).stdout
run('docker','exec',N,'mkdir','-p','/tmp/lv'); run('docker','cp','tests/klayout_spans.py',f'{N}:/tmp/lv/')
tot=bad=0; per={}
for f,cell,fr in [('uart_top',None,(.1,.27,.5,.731)),('tele_ota',None,(.2,.35,.5,.8)),('sky130_sram_2kbyte_1rw1r_32x512_8',None,(.3,.52)),
             ('RM_IHPSG13_1P_1024x64_c2_bm_bist',None,(.4,.77)),('npn_10p00x10p00',None,(.3,.5)),('sky130_fd_io',None,(.2,.4)),
             ('ics55_svt','DFFRQX1H9S',(.2,.3,.7))]:
    g=f'samples/{f}.gds'
    if not os.path.exists(g): print('skip',f); continue
    run('docker','cp',g,f'{N}:/tmp/lv/')
    opt=['--layermap','samples/icsprout55.layermap'] if f.startswith('ics55') else []
    if opt and cell:
        names=[c['name'] for c in json.loads(run(L,'cells',g,*opt,'--json'))['cells']]
        opt+=['--cell',cell if cell in names else names[0]]
    i=json.loads(run(L,'info',g,*opt,'--json'))
    lay={l['id']:l['gds'] for l in i['layers'] if l['kind']!='marker'}
    b=i['bbox_um']
    for t in fr:
        y=round((b[1]+(b[3]-b[1])*t)*1000); x0=b[0]-1
        vis=[k for k in lay if k not in('active','nimplant','pimplant')]
        run(L,'section',g,*opt,'-o','out/s.json','--line',f'{x0},{y/1000},{b[2]+1},{y/1000}','--layers',','.join(vis))
        s=json.load(open('out/s.json'))['slabs']
        # The p-well spans the whole cell; its ends are the only thing taken from LithoView.
        w=[a for a in s if a['layer'] in('pwell','nwell')]; ends=[round(v*1000) for v in (min(a['t0'] for a in w)+x0,max(a['t1'] for a in w)+x0)] if w else [0,0]
        json.dump({'layers':lay,'bare_active':'n' if i['tech'].startswith('ihp') else None,'x':ends},open('out/lay.json','w'))
        run('docker','cp','out/lay.json',f'{N}:/tmp/lv/')
        r=run('docker','exec',N,'python3','/tmp/lv/klayout_spans.py',f'/tmp/lv/{f}.gds',i['top_cell'],str(y),'/tmp/lv/lay.json')
        ref=json.loads(r[r.index('{"'):])
        for k in ref:
            if k not in lay: 
                if ref[k] and not (k=='pwell' and not w): bad+=1; print('MISSING',f,y,k,len(ref[k]))
                continue
            v=[a for a in s if a['layer']==k]
            if k in('pwell','nwell'): lo=min([a['z0'] for a in v],default=0); v=[a for a in v if a['z0']==lo]
            v=sorted([a['t0']+x0,a['t1']+x0] for a in v); m=[]
            for a,c in v:
                a,c=round(a*1000,2),round(c*1000,2)
                if m and a<=m[-1][1]+.01: m[-1][1]=max(m[-1][1],c)
                else: m.append([a,c])
            tot+=len(ref[k]); per[k]=per.get(k,0)+len(ref[k])
            ok=len(m)==len(ref[k]) and all(abs(p[0]-q[0])<=1.5 and abs(p[1]-q[1])<=1.5 for p,q in zip(m,ref[k]))
            if not ok: bad+=1; print('DIFF',f,y,k,len(m),len(ref[k]),[(p,q) for p,q in zip(m,ref[k]) if abs(p[0]-q[0])>1.5 or abs(p[1]-q[1])>1.5][:2])
print({k:v for k,v in per.items() if not k.startswith(('met','via'))})
print('spans compared',tot,'layer mismatches',bad)
sys.exit(bad>0)
