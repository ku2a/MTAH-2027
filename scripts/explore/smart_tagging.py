from common import *
sys.path.insert(0, os.path.join(OFF, "starter")); sys.path.insert(0, OFF)
import load_smart_tagging as lst
# games.py builds <data_dir>/tactical/BAR-ATH_*, so hand it the parent of the real folder
ev = lst.load(data_dir=os.path.dirname(atd.source_dir("tactical")))
print(lst.check_time_base(ev))
df = pd.DataFrame([{**{k:v for k,v in e.items() if k!="tags"}, **e["tags"]} for e in ev])
df["dur"] = (df.end_frame-df.start_frame)/25
print(df.columns.tolist())
print(df.groupby("code").dur.describe()[["count","mean","50%","min","max"]].round(1))
print(df.groupby(["code","Team"]).size().unstack(fill_value=0))
gt = gt_codes()
w = df[(df.start_frame<HI)&(df.end_frame>LO)].sort_values("start_frame")
print("\nEvents overlapping public window:")
for _,r in w.iterrows():
    seg = gt[max(r.start_frame,LO):min(r.end_frame,HI)]
    comp = {l:round(float(np.mean(seg==k)),2) for k,l in enumerate("HAD")}
    print(f"{r.start_frame:>6}-{r.end_frame:>6} {r.code:<30} team={str(r.get('Team')):<13} type={str(r.get('Type')):<18} GT={comp}")
# set pieces vs D
sp = df[df.code=="SET PIECES"].sort_values("start_frame")
print("\nSet pieces:")
print(sp[["start_frame","end_frame","dur","Team","Type","Half"]].to_string())
df.to_pickle("st.pkl")
