"""Checks the four-layer viewer in a real browser (headless), on every frame of every play, and its data against the saved files (LOG.md, 2026-12-23).

    .venv/bin/python -m p1.together4_check CHROME FOLDER     -> tables/viewer_check.csv, pictures in FOLDER"""
import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from .common import load_config, out_dir

TEST = """<script>
(()=>{const bad=[],say=(...a)=>{if(bad.length<20)bad.push(a.join(' '))};let frames=0;window.onerror=e=>say('error',e);
DATA.plays.forEach((p,i)=>{load(i);for(let v=0;v<p.n;v++){set(v);frames++;if(($('left').innerHTML+$('field').innerHTML).match(/NaN|undefined|Infinity/))say(p.label,v,'blank number');const w=strip.path.X(v);
 for(const l of LAY){const q=strip[l],b=$('n_'+l),h=b.querySelector('h3').textContent,P=l=='speed'?p.speed_:p[l];let e=null;for(const z of P)if(z.a<=v)e=z;if(l=='four'&&e&&v>e.b)e=null;
  if(Math.abs(+q.cur.getAttribute('x1')-w)>.01)say(p.label,v,l,'line');if(Math.abs(+q.clip.getAttribute('width')-w-.6)>.01)say(p.label,v,l,'clip');if(q.faint.style.display!='none')say(p.label,v,l,'ahead shown');
  if(e?!h.endsWith('type '+(l=='four'?e.name:e.type)):!h.startsWith('No piece'))say(p.label,v,l,h);if(b.dataset.frame!=v)say(p.label,v,l,'panel frame')}
 if(Math.abs(fld.dot.getAttribute('cx')-fld.X(p.x[v]))>.01||+$('slide').value!=v||$('ft').textContent!=(v/10).toFixed(1)+' s')say(p.label,v,'dot, slider or clock')}
 if(strip.four&&$('s_four').querySelectorAll('rect').length!=2*p.four.length+2)say(p.label,'boxes')});
const o=document.createElement('pre');o.id='result';o.textContent=JSON.stringify({plays:DATA.plays.length,frames,bad});document.body.innerHTML='';document.body.appendChild(o)})()
</script></body>"""


def main():
    chrome, folder = sys.argv[1], Path(sys.argv[2]); folder.mkdir(parents=True, exist_ok=True); od = out_dir(load_config(), "reports", "layers", "together_4"); page = (od / "viewer.html").read_text(); assert not re.search(r"(src|href)=[\"']https?:|@import|fetch\(", page), "loads something from outside"; f = folder / "test.html"; f.write_text(page.replace("</body>", TEST)); go = lambda *a: subprocess.run([chrome, "--headless", "--disable-gpu", "--no-sandbox", "--window-size=1500,1000", *a], capture_output=True, text=True, timeout=300).stdout
    R = json.loads(re.search(r'<pre id="result">(.*?)</pre>', go("--virtual-time-budget=250000", "--dump-dom", f.as_uri()), re.S)[1]); print(R)
    P = pd.read_parquet(out_dir(load_config(), "reports", "layers", "fixed4_v1_final") / "pieces.parquet"); g = {k: v for k, v in P.groupby(["data", "id"])}; D = json.loads(page.split("const DATA=")[1].split(";\n")[0].replace("<\\/", "</")); S = pd.read_csv(out_dir(load_config(), "reports", "layers", "together") / "plays_shown.csv"); miss = 0
    for p, k in zip(D["plays"], zip(S["data"], S["number"])): z = g[k]; c = z.games_type_with_direction if p["game"] else z.combine_type_with_direction; miss += [q["name"] for q in p["four"]] != c.tolist() or [q["a"] for q in p["four"]] != z.first_frame.tolist()
    old = (od.parent / "together/viewer.html").read_text(); O = json.loads(old.split("const DATA=")[1].split(";\n")[0].replace("<\\/", "</")); same = all({a: b for a, b in p.items() if a != "four"} == q for p, q in zip(D["plays"], O["plays"])) and len(D["plays"]) == len(O["plays"])
    pd.DataFrame([{"plays": R["plays"], "frames checked": R["frames"], "problems": len(R["bad"]), "plays with other pieces than v1.0": miss, "the other three layers equal the old viewer": same}]).to_csv(od / "tables/viewer_check.csv", index=False); print("other pieces than v1.0:", miss, "old viewer's data the same:", same)
    for n, (i, v, more) in enumerate(((0, 30, ""), (1, 22, "$('ahead').click();"), (23, 60, "$('ahead').click();"))): h = folder / f"shot{n}.html"; h.write_text(page.replace("</body>", f"<script>load({i});set({v});{more}</script></body>")); go(f"--screenshot={folder}/shot{n}.png", h.as_uri())
    assert not R["bad"] and not miss and same


if __name__ == "__main__":
    main()
