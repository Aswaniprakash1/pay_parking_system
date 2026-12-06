parking_model.p is the supplied Kaggle SVC that predicts EMPTY/ OCCUPIED for
15x15 BGR parking-space crops. The app evaluates its RBF decision function
with NumPy and a restricted unpickler; scikit-learn is not a runtime dependency.

argus_yolo11l_1280.pt is the ParkAI vehicle detector. It is the official
RoblabWhGe/ARGUS-YOLO YOLO11-L checkpoint, loaded at imgsz=1280 with class
1 mapped to the generic vehicle label. It is used with ByteTrack for track IDs.

The matching parking masks live in data/parking_reference. ParkAI uses them
only when their aspect ratio and sampled edge alignment agree with the video.
Other videos continue through automatic line-based polygon calibration.
