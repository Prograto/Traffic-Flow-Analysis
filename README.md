# 🚦 Traffic Flow Analysis

## 📌 Objective

The goal of this project is to analyze traffic flow by detecting, tracking, and counting vehicles across **three lanes** using computer vision. Vehicles are detected using **YOLOv8**, tracked with a custom implementation of the **SORT algorithm** (Kalman Filter + IOU matching), and counted when crossing defined lane counting lines. The system outputs an annotated video and a CSV report with vehicle details.

---

## 🛠 Requirements

Install dependencies:

```bash
pip install ultralytics opencv-python numpy pandas filterpy scipy
```

Optional (for faster Hungarian matching):

```bash
pip install lap
```

---

## 🎥 Input Video

The system uses the video:
`4K Road traffic video for object detection and tracking.mp4`

You can replace it with any traffic video (update the filename in the script).

---

## 🚀 How to Run

1. Clone/download this repository.
2. Place your input video in the project directory.
3. Run the script:

```bash
python main.py
```

4. Press **`q`** to exit before the video ends.

---

## 📂 Outputs

1. **Annotated Video** → `output_annotated.mp4`

   * Red polygons → lane boundaries
   * Blue horizontal lines → counting lines
   * Green bounding boxes → detected vehicles
   * White text → vehicle IDs (`L1_3` means 3rd vehicle in lane 1)
   * Yellow text → running lane counts

2. **CSV File** → `vehicle_counts.csv`
   Columns:

   * `VehicleID` → Lane-based ID (e.g., `L1_1`, `L2_3`) since license plates are not detected
   * `Lane` → Lane number (1, 2, or 3)
   * `Frame` → Frame number where the vehicle was counted
   * `Timestamp` → Time in seconds

3. **Console Output** → Summary of total vehicle counts per lane.

---

## 📊 Example Console Output

```
Final Vehicle Counts:
Lane 1: 24
Lane 2: 18
Lane 3: 31
```

---

## ⚙️ How it Works

1. **Detection** → YOLOv8 detects objects; only vehicles (`car`, `motorcycle`, `bus`, `truck`) are kept.
2. **Tracking** → SORT tracker assigns consistent IDs to vehicles across frames.
3. **Lane Assignment** → Each vehicle’s center point is checked against lane polygons.
4. **Counting** → A vehicle is counted once when it crosses its lane’s counting line.
5. **Output** → Annotated video, CSV log, and console summary.

---

## ⚠️ Notes & Limitations

* Current counting logic works for **downward-moving vehicles** only.
* Lane polygons are **hardcoded** for the provided video; adjust them for a new dataset.
* Vehicle IDs like `L1_1`, `L2_3` are **not license plates**; they are internal identifiers.
* At the closing part of the video, **non-linear lane movement** is also handled using the SORT filter for more robust tracking.
* Inaccuracy may occur if:

  * Vehicles switch lanes near counting lines.
  * Vehicles overlap heavily.

**Improvements possible:**

* Use **bottom-center** of bounding box instead of midpoint for better crossing detection.
* Add **direction-aware counting** (upward & downward).
* Fine-tune detection thresholds to reduce false positives.

---

## 📸 Screenshots & Demo Video

![Alt text](./vehicle_Detection.png)
![Alt text](./code_img.png)
![Alt text](./Trafic.png)
* Demo video link: https://drive.google.com/file/d/1BiFiZXJx2_8nyzU91JazIBLPBW9XdfjR/view?usp=drive_link

---
