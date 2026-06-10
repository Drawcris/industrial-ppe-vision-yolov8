import os
from ultralytics import YOLO


def bbox_area(bbox):
    x1, y1, x2, y2 = bbox
    return max(0.0, x2 - x1) * max(0.0, y2 - y1)


def intersection_area(box_a, box_b):
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)
    return bbox_area((ix1, iy1, ix2, iy2))


def box_center(bbox):
    x1, y1, x2, y2 = bbox
    return ((x1 + x2) / 2.0, (y1 + y2) / 2.0)


class SafetyInference:
    def __init__(self, model_path=None):
        custom_path = "runs/detect/ppe_monitoring/weights/best.pt"

        if model_path is not None and os.path.exists(model_path):
            ppe_path = model_path
        elif os.path.exists(custom_path):
            ppe_path = custom_path
            print(f"Loading custom trained model from {custom_path}")
        else:
            ppe_path = "yolov8n.pt"
            print("Custom model not found, falling back to yolov8n.pt")

        self.ppe_model = YOLO(ppe_path)
        self.person_model = YOLO("yolov8n.pt")
        self.class_names = {0: "Helmet", 1: "No Helmet", 2: "Vest"}

    def _detect_ppe(self, image_path):
        results = self.ppe_model(image_path, conf=0.15, verbose=False)
        detections = []

        for result in results:
            for box in result.boxes:
                bbox = box.xyxy[0].tolist()
                conf = float(box.conf[0])
                cls = int(box.cls[0])
                label = self.class_names.get(cls, "Unknown")

                detections.append(
                    {
                        "bbox": bbox,
                        "confidence": conf,
                        "class_id": cls,
                        "label": label,
                        "kind": "ppe",
                        "is_violation": cls == 1,
                    }
                )

        return detections

    def _detect_people(self, image_path):
        results = self.person_model(image_path, classes=[0], conf=0.2, verbose=False)
        people = []

        for result in results:
            for box in result.boxes:
                people.append(
                    {
                        "bbox": box.xyxy[0].tolist(),
                        "confidence": float(box.conf[0]),
                    }
                )

        return people

    def _belongs_to_person(self, item_bbox, person_bbox, min_overlap=0.35):
        item_area = bbox_area(item_bbox)
        if item_area == 0:
            return False

        overlap_ratio = intersection_area(item_bbox, person_bbox) / item_area
        if overlap_ratio < min_overlap:
            return False

        cx, cy = box_center(item_bbox)
        px1, py1, px2, py2 = person_bbox
        return px1 <= cx <= px2 and py1 <= cy <= py2

    def _is_upper_body_item(self, item_bbox, person_bbox):
        _, cy = box_center(item_bbox)
        px1, py1, px2, py2 = person_bbox
        person_height = max(1.0, py2 - py1)
        relative_y = (cy - py1) / person_height
        return 0.0 <= relative_y <= 0.45

    def _is_torso_item(self, item_bbox, person_bbox):
        _, cy = box_center(item_bbox)
        px1, py1, px2, py2 = person_bbox
        person_height = max(1.0, py2 - py1)
        relative_y = (cy - py1) / person_height
        return 0.2 <= relative_y <= 0.85

    def _assess_people(self, people, ppe_detections):
        assessments = []

        helmets = [item for item in ppe_detections if item["class_id"] == 0]
        heads = [item for item in ppe_detections if item["class_id"] == 1]
        vests = [item for item in ppe_detections if item["class_id"] == 2]

        for index, person in enumerate(people, start=1):
            person_bbox = person["bbox"]

            has_helmet = any(
                self._belongs_to_person(item["bbox"], person_bbox)
                and self._is_upper_body_item(item["bbox"], person_bbox)
                for item in helmets
            )
            has_head = any(
                self._belongs_to_person(item["bbox"], person_bbox)
                and self._is_upper_body_item(item["bbox"], person_bbox)
                for item in heads
            )
            has_vest = any(
                self._belongs_to_person(item["bbox"], person_bbox)
                and self._is_torso_item(item["bbox"], person_bbox)
                for item in vests
            )

            missing_helmet = has_head or not has_helmet
            missing_vest = not has_vest

            issues = []
            if missing_helmet:
                issues.append("no helmet")
            if missing_vest:
                issues.append("no vest")

            assessments.append(
                {
                    "bbox": person_bbox,
                    "confidence": person["confidence"],
                    "class_id": 100,
                    "label": "Person OK" if not issues else f"Person: {', '.join(issues)}",
                    "kind": "person",
                    "person_id": index,
                    "has_helmet": has_helmet,
                    "has_head": has_head,
                    "has_vest": has_vest,
                    "missing_helmet": missing_helmet,
                    "missing_vest": missing_vest,
                    "is_violation": bool(issues),
                }
            )

        return assessments

    def detect(self, image_path):
        ppe_detections = self._detect_ppe(image_path)
        people = self._detect_people(image_path)
        person_assessments = self._assess_people(people, ppe_detections)
        return person_assessments + ppe_detections


inference = SafetyInference()
