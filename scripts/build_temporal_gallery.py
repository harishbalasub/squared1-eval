"""Build three paired looping scene players from verified diagnostic recordings."""
from pathlib import Path
import argparse,base64,json,re
ROOT=Path(__file__).resolve().parents[1]
p=argparse.ArgumentParser();p.add_argument('--recordings',type=Path,required=True);a=p.parse_args()
blog=ROOT/'publication/blog';template=(ROOT/'squared1/temporal_playback.html').read_text()
style='''<style>
html,body{margin:0;overflow:hidden}main{padding:6px;max-width:none}main>h1,#meta,main>p,main>.panel,footer{display:none}.views{margin:0;gap:10px;grid-template-columns:minmax(0,1fr) minmax(0,1fr);align-items:start}.panel{padding:8px;min-width:0;height:440px;overflow:hidden}h2{font-size:15px;line-height:20px;height:20px;margin:0 0 8px;white-space:nowrap}.views p{display:none}.controls{gap:6px;margin:0 0 8px;height:64px;overflow:hidden;align-content:center}#graph{height:240px;width:100%}video{display:block;width:100%;height:240px;object-fit:contain}.views section:first-child h2{margin-bottom:80px}label{font-size:10px}select{max-width:115px;padding:3px}input[type=range]{width:70px;max-width:70px}.legend{font-size:10px;line-height:15px;height:75px;overflow:hidden;margin-top:8px}@media(max-width:600px){main{padding:4px}.views{grid-template-columns:minmax(0,1fr) minmax(0,1fr);gap:6px}h2{font-size:12px}.panel{padding:5px}}
</style>'''
loop='''
video.muted=true;video.loop=true;
if(!window.matchMedia('(prefers-reduced-motion: reduce)').matches){
 video.play().catch(()=>{$('play').textContent='Play loop'});
}
'''
items=[];reports=[]
archive=json.loads((ROOT/'evidence/temporal_bc_seed101.json').read_text())
archive={e['seed']:e for e in archive['episodes']}
for scene in (950000,950001,950002):
 source=a.recordings/f'example_scene{scene}'
 data=json.loads((source/'trace.json').read_text())
 assert data['native_action_parity'] is True and data['success'] and not data['physics_error']
 assert data['initial_state_sha256']==archive[scene]['initial_state_sha256']
 assert data['steps']==archive[scene]['steps'] and data['success']==archive[scene]['success']
 for f in data['frames']: f.pop('memory',None) # memory panel is no longer displayed
 html=template.replace('</style>','</style>'+style,1)
 html=html.replace('preload="auto" playsinline','preload="auto" playsinline muted loop')
 html=html.replace('__TRACE_DATA__',json.dumps(data,separators=(',',':')).replace('</','<\\/'))
 html=html.replace('__VIDEO_DATA__',base64.b64encode((source/'rollout.mp4').read_bytes()).decode())
 html=html.replace('</script>',loop+'</script>')
 (blog/f'assets/temporal_scene{scene}_paired.html').write_text(html)
 items.append(f'<figure class="paired-scene"><figcaption><strong>Evaluation scene {scene}</strong> · success · training seed 101 · epoch 300</figcaption><iframe src="assets/temporal_scene{scene}_paired.html" title="Scene {scene}: looping simulation beside synchronized 3D robot–object graph" loading="lazy" allow="autoplay" height="455"></iframe></figure>')
 reports.append({k:data[k] for k in ('scene','success','steps','initial_state_sha256','action_sha256','native_action_parity','checkpoint_sha256')})
gallery='<div class="paired-gallery">'+''.join(items)+'</div>'
intro='<section><h2>See Temporal GNN BC policy on 3 evaluation scenes</h2><p>One Temporal GNN BC policy (training seed 101, epoch 300) runs on three different evaluation scenes: 950000–950002. Each successful example pairs a looping simulation with its synchronized 3D robot–object graph. Edge width shows message magnitude; select a node to highlight its incoming messages. These examples illustrate behavior, not the overall success rate of 71/100. All three replays match the archived initial states and outcomes, and diagnostic recording preserves the native actions. Original recordings remain archived.</p>'
for name in ('article.html','index.html'):
 file=blog/name;text=file.read_text()
 start=text.index('<section><h2>See Temporal GNN BC policy on ');end=text.index('</section>',start)+len('</section>')
 file.write_text(text[:start]+intro+gallery+'</section>'+text[end:])
css=blog/'square.css';s=css.read_text()
if '.paired-scene iframe' not in s:s+='\n.paired-gallery{display:grid;grid-template-columns:1fr;gap:24px}.paired-scene{margin:0}.paired-scene figcaption{margin:12px 0}.paired-scene iframe{display:block;width:100%;border:1px solid #ccd8d3;border-radius:10px;background:#f4f7fa}\n'
css.write_text(s)
(blog/'assets/temporal_gallery_validation.json').write_text(json.dumps(reports,indent=2)+'\n')
print('Built three synchronized looping scene players, with archived results and native-action parity verified.')
