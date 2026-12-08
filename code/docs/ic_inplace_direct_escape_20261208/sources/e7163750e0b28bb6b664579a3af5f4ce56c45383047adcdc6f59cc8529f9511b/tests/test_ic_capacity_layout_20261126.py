import json
import os
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.collections import PatchCollection
from cultiv.ic_capacity import parallel_prefix


def test_plot_known_witnesses():
    root=Path(__file__).resolve().parents[1]
    out=Path(os.environ['COLLAB_METRICS_FILE']).parent
    packings=[]
    for D in [15,19,23]:
        name='20261126-095728-327441/pytest-outer-diagnostic/packing_D15.json' if D==15 else f'20261126-100044-479553/pytest-outer-diagnostic/symmetric_D{D}.json'
        packings.append(json.loads((root/'.collab/checks'/name).read_text()))
    plot_packings(packings,out)


def plot_packings(packings,out):
    fig,axes=plt.subplots(1,3,figsize=(17,6),constrained_layout=True)
    for ax,packing in zip(axes,packings):
        D=packing['D']
        circuit,_,owner=parallel_prefix(packing)
        coords={i:complex(*p[:2]) for i,p in circuit.get_final_qubit_coordinates().items()}
        cmap=plt.get_cmap('turbo');n=len(packing['placements'])
        patches=[];colors=[]
        for i,q in coords.items():
            patches.append(Rectangle((q.real-.47,q.imag-.47),.94,.94))
            colors.append(cmap((owner[i]*.61803398875)%1) if i in owner else (.9,.9,.9,1))
        ax.add_collection(PatchCollection(patches,facecolor=colors,edgecolor='white',linewidth=.15,alpha=.6))
        edges=set()
        for inst in circuit:
            if inst.name=='CX':
                ts=inst.targets_copy()
                for a,b in zip(ts[::2],ts[1::2]):edges.add(tuple(sorted((a.value,b.value))))
        for a,b in edges:
            ax.plot([coords[a].real,coords[b].real],[coords[a].imag,coords[b].imag],color='#293948',lw=.45,zorder=2)
        ax.scatter([q.real for q in coords.values()],[q.imag for q in coords.values()],s=2,color='#293948',zorder=3)
        for site,p in enumerate(packing['placements']):
            points=[complex(*q) for q in p['support_xy']]
            c=sum(points)/len(points)
            ax.text(c.real,c.imag,str(site+1),ha='center',va='center',fontsize=5.5,color='black',bbox=dict(facecolor='white',alpha=.8,pad=.35,edgecolor='none'),zorder=4)
        ax.set_aspect('equal');ax.autoscale_view();ax.invert_yaxis()
        ax.set_title(f'D = {D}: {n} simultaneous ICs',fontsize=13)
        ax.set_xlabel('Physical x');ax.set_ylabel('Physical y')
    fig.suptitle('Verified feasible d1 = 3 IC layouts (15 qubits per IC; no extra padding)\nColors identify separate ICs, not stabilizer types. Grey cells are unused allocated qubits.',fontsize=12)
    fig.savefig(out/'known_layouts.png',dpi=180)
    fig.savefig(out/'known_layouts.svg')
    plt.close(fig)
