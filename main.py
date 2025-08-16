import cv2
import numpy as np
import pandas as pd
from ultralytics import YOLO
from filterpy.kalman import KalmanFilter

def linear_assignment(cost_matrix):
    try:
        import lap
        _, x, y = lap.lapjv(cost_matrix, extend_cost=True)
        return np.array([[y[i], i] for i in range(len(y)) if y[i] >= 0])
    except:
        from scipy.optimize import linear_sum_assignment
        x, y = linear_sum_assignment(cost_matrix)
        return np.array(list(zip(x, y)))

def iou(bb1, bb2):
    xx1, yy1 = np.maximum(bb1[0], bb2[0]), np.maximum(bb1[1], bb2[1])
    xx2, yy2 = np.minimum(bb1[2], bb2[2]), np.minimum(bb1[3], bb2[3])
    w, h = np.maximum(0., xx2 - xx1), np.maximum(0., yy2 - yy1)
    inter = w * h
    return inter / ((bb1[2]-bb1[0])*(bb1[3]-bb1[1]) + (bb2[2]-bb2[0])*(bb2[3]-bb2[1]) - inter)

class KalmanBoxTracker:
    count = 0
    def __init__(self, bbox):
        self.kf = KalmanFilter(dim_x=7, dim_z=4)
        self.kf.F = np.array([[1,0,0,0,1,0,0],
                              [0,1,0,0,0,1,0],
                              [0,0,1,0,0,0,1],
                              [0,0,0,1,0,0,0],
                              [0,0,0,0,1,0,0],
                              [0,0,0,0,0,1,0],
                              [0,0,0,0,0,0,1]])
        self.kf.H = np.array([[1,0,0,0,0,0,0],
                              [0,1,0,0,0,0,0],
                              [0,0,1,0,0,0,0],
                              [0,0,0,1,0,0,0]])
        self.kf.R[2:,2:] *= 10.
        self.kf.P[4:,4:] *= 1000.
        self.kf.P *= 10.
        self.kf.Q[-1,-1] *= 0.01
        self.kf.Q[4:,4:] *= 0.01
        self.kf.x[:4] = bbox.reshape((4,1))
        self.time_since_update, self.id, self.history = 0, KalmanBoxTracker.count, []
        KalmanBoxTracker.count += 1
        self.hits, self.hit_streak, self.age = 0, 0, 0

    def update(self, bbox):
        self.time_since_update, self.history = 0, []
        self.hits, self.hit_streak = self.hits+1, self.hit_streak+1
        self.kf.update(bbox)

    def predict(self):
        if (self.kf.x[6] + self.kf.x[2]) <= 0: self.kf.x[6] *= 0
        self.kf.predict()
        self.age += 1
        if self.time_since_update > 0: self.hit_streak = 0
        self.time_since_update += 1
        self.history.append(self.kf.x)
        return self.history[-1]

    def get_state(self): return self.kf.x[:4]

class Sort:
    def __init__(self, max_age=1, min_hits=3, iou_threshold=0.3):
        self.max_age, self.min_hits, self.iou_threshold = max_age, min_hits, iou_threshold
        self.trackers, self.frame_count = [], 0

    def update(self, dets=np.empty((0, 5))):
        self.frame_count += 1
        trks, to_del, ret = np.zeros((len(self.trackers), 5)), [], []
        for t, trk in enumerate(self.trackers):
            pos = np.squeeze(trk.predict())
            if len(pos) < 4: to_del.append(t); continue
            trks[t, :] = [pos[0], pos[1], pos[2], pos[3], 0]
        for t in reversed(to_del): self.trackers.pop(t)

        matched, unmatched_dets, _ = associate_detections_to_trackers(dets, trks, self.iou_threshold)
        for m in matched: self.trackers[m[1]].update(dets[m[0], :4])
        for i in unmatched_dets: self.trackers.append(KalmanBoxTracker(dets[i, :4]))

        i = len(self.trackers)
        for trk in reversed(self.trackers):
            pos = np.squeeze(trk.get_state())
            if len(pos) >= 4:
                d = [pos[0], pos[1], pos[2], pos[3]]
                if (trk.time_since_update < 1) and (trk.hit_streak >= self.min_hits or self.frame_count <= self.min_hits):
                    ret.append(np.concatenate((d, [trk.id+1])).reshape(1, -1))
            i -= 1
            if trk.time_since_update > self.max_age: self.trackers.pop(i)
        return np.concatenate(ret) if len(ret) > 0 else np.empty((0, 5))

def associate_detections_to_trackers(detections, trackers, iou_threshold=0.3):
    if len(trackers) == 0: return np.empty((0, 2), int), np.arange(len(detections)), np.empty((0, 5), int)
    iou_matrix = np.zeros((len(detections), len(trackers)), np.float32)
    for d, det in enumerate(detections):
        for t, trk in enumerate(trackers): iou_matrix[d, t] = iou(det, trk)
    matched = linear_assignment(-iou_matrix)
    unmatched_dets = [d for d in range(len(detections)) if d not in matched[:, 0]]
    unmatched_trks = [t for t in range(len(trackers)) if t not in matched[:, 1]]
    matches = []
    for m in matched:
        if iou_matrix[m[0], m[1]] < iou_threshold: unmatched_dets.append(m[0]); unmatched_trks.append(m[1])
        else: matches.append(m.reshape(1, 2))
    matches = np.concatenate(matches, axis=0) if len(matches) > 0 else np.empty((0, 2), int)
    return matches, np.array(unmatched_dets), np.array(unmatched_trks)

model = YOLO("yolov8n.pt")
cap = cv2.VideoCapture("4K Road traffic video for object detection and tracking.mp4")
tracker = Sort(max_age=20, min_hits=3, iou_threshold=0.3)

lanes = {1: np.array([[-50,300],[450,300],[450,720],[-50,720]],int),
         2: np.array([[450,300],[750,300],[750,720],[450,720]],int),
         3: np.array([[750,300],[1280,300],[1280,720],[750,720]],int)}
for lid in lanes: lanes[lid] += np.array([30,0])

lane_line = {1:420, 2:400, 3:420}
vehicle_classes = [2,3,5,7]
lane_counts, lane_id_counters = {1:set(),2:set(),3:set()}, {1:0,2:0,3:0}
already_counted, last_positions, records = {1:set(),2:set(),3:set()}, {}, []

fps, frame_num = cap.get(cv2.CAP_PROP_FPS), 0
out = cv2.VideoWriter("output_annotated.mp4", cv2.VideoWriter_fourcc(*"mp4v"), fps, (int(cap.get(3)), int(cap.get(4))))

while True:
    ret, frame = cap.read()
    if not ret: break
    frame_num += 1

    results, detections = model(frame, stream=True, verbose=False), []
    for result in results:
        for box in result.boxes:
            if int(box.cls[0]) in vehicle_classes:
                x1,y1,x2,y2,conf = *box.xyxy[0], float(box.conf[0])
                detections.append([x1,y1,x2,y2,conf])

    if len(detections)==0: out.write(frame); continue
    tracked = tracker.update(np.array(detections))

    for obj in tracked:
        if len(obj)<5: continue
        x1,y1,x2,y2,tid = obj
        cx, cy = int((x1+x2)/2), int((y1+y2)/2)
        prev_y, last_positions[tid] = last_positions.get(tid), cy
        for lane_id, poly in lanes.items():
            if cv2.pointPolygonTest(poly,(cx,cy),False)>=0:
                if prev_y and prev_y < lane_line[lane_id] <= cy and tid not in already_counted[lane_id]:
                    lane_id_counters[lane_id]+=1
                    cid=f"L{lane_id}_{lane_id_counters[lane_id]}"
                    lane_counts[lane_id].add(tid)
                    already_counted[lane_id].add(tid)
                    records.append([cid,lane_id,frame_num,frame_num/fps])
                cv2.rectangle(frame,(int(x1),int(y1)),(int(x2),int(y2)),(0,255,0),2)
                cv2.putText(frame,f"L{lane_id}_{lane_id_counters[lane_id]}",(int(x1),int(y1)-5),
                            cv2.FONT_HERSHEY_SIMPLEX,0.6,(255,255,255),2)

    for lane_id, poly in lanes.items():
        cv2.polylines(frame,[poly],True,(0,0,255),2)
        cv2.line(frame,(0,lane_line[lane_id]),(frame.shape[1],lane_line[lane_id]),(255,0,0),2)
        cv2.putText(frame,f"Lane {lane_id}: {len(lane_counts[lane_id])}",(50,50+lane_id*30),
                    cv2.FONT_HERSHEY_SIMPLEX,1,(0,255,255),2)

    out.write(frame)
    cv2.imshow("Traffic Analysis",frame)
    if cv2.waitKey(1)&0xFF==ord('q'): break

cap.release(); out.release(); cv2.destroyAllWindows()
pd.DataFrame(records,columns=["VehicleID","Lane","Frame","Timestamp"]).to_csv("vehicle_counts.csv",index=False)

print("\nFinal Vehicle Counts:")
for lane_id in lanes: print(f"Lane {lane_id}: {len(lane_counts[lane_id])}")
