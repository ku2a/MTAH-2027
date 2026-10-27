from common import *
import cv2
tr = atd.load(); gt = gt_codes()
hp = os.path.join(atd.source_dir("tactical"), "BAR-ATH_tactical_homography.csv")
t = pd.read_csv(hp)
print(t.shape, t.columns.tolist()); print(t.valid.mean(), t.reprojection_error.describe().round(3).to_dict())
M = t[[f"h{r}{c}" for r in range(3) for c in range(3)]].values.reshape(-1,3,3)
# image centre (960,540) back to pitch
Minv = np.linalg.inv(M)
p = Minv @ np.array([960,540,1.0])
cx, cy = p[:,0]/p[:,2], p[:,1]/p[:,2]
print("camera centre on pitch x pct", np.percentile(cx,[1,50,99]).round(3), " y pct", np.percentile(cy,[1,50,99]).round(3))
dH = np.abs(np.diff(M.reshape(-1,9),axis=0)).sum(1)
print("frames where homography changes: %.3f"%np.mean(dH>1e-6))
# visible pitch width: project image left/right edges at mid height
pl = Minv @ np.array([0,540,1.0]); pr = Minv @ np.array([1920,540,1.0])
width = (pr[:,0]/pr[:,2]-pl[:,0]/pl[:,2])*105.3
print("visible width at mid-height (m) pct", np.percentile(width,[1,50,99]).round(1))
bv = tr.balon_visible; HALVES=[(11185,90652),(110808,190198)]
g = np.zeros(len(bv),bool)
for a,b in HALVES: g[a:b]=True
m = g & bv
print("corr camera centre x vs ball x (graded, ball visible): %.3f"%np.corrcoef(cx[m], tr.balon[m,0])[0,1])
print("corr camera centre y vs ball y: %.3f"%np.corrcoef(cy[m], tr.balon[m,1])[0,1])
err = (cx[m]-tr.balon[m,0])*105.3
print("abs error camera-centre x vs ball x (m) pct", np.percentile(np.abs(err),[25,50,75,90]).round(1))
# with lag: camera may lag the ball
for lag in [0,12,25,50]:
    mm = m.copy(); mm[:lag]=False
    idx = np.flatnonzero(mm)
    idx = idx[idx+lag < len(cx)]
    print(" lag",lag,"median |cam(t+lag)-ball(t)| m: %.2f"%np.median(np.abs(cx[idx+lag]-tr.balon[idx,0])*105.3))
# compare with player centroid
cen = tr.centroide()
print("median |player centroid x - ball x| m: %.2f"%np.median(np.abs(cen[m,0]-tr.balon[m,0])*105.3))
np.save("cam_centre.npy", np.c_[cx,cy,width])
cap = cv2.VideoCapture(os.path.join(ROOT,"data","BAR-ATH_tactical-001.mp4"))
print("video frames", cap.get(cv2.CAP_PROP_FRAME_COUNT), "fps", cap.get(cv2.CAP_PROP_FPS), cap.get(cv2.CAP_PROP_FRAME_WIDTH), cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
