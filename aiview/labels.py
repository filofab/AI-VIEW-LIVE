"""Italian names, groups and colours for the 80 COCO classes YOLO detects."""

from __future__ import annotations

# coco name -> (label shown on screen, group)
CLASSES: dict[str, tuple[str, str]] = {
    "person": ("PERSONA", "person"),
    "bicycle": ("BICI", "vehicle"), "car": ("AUTO", "vehicle"), "motorcycle": ("MOTO", "vehicle"),
    "airplane": ("AEREO", "vehicle"), "bus": ("BUS", "vehicle"), "train": ("TRENO", "vehicle"),
    "truck": ("CAMION", "vehicle"), "boat": ("BARCA", "vehicle"),
    "traffic light": ("SEMAFORO", "street"), "fire hydrant": ("IDRANTE", "street"),
    "stop sign": ("STOP", "street"), "parking meter": ("PARCHIMETRO", "street"), "bench": ("PANCHINA", "street"),
    "bird": ("UCCELLO", "animal"), "cat": ("GATTO", "animal"), "dog": ("CANE", "animal"),
    "horse": ("CAVALLO", "animal"), "sheep": ("PECORA", "animal"), "cow": ("MUCCA", "animal"),
    "elephant": ("ELEFANTE", "animal"), "bear": ("ORSO", "animal"), "zebra": ("ZEBRA", "animal"),
    "giraffe": ("GIRAFFA", "animal"),
    "backpack": ("ZAINO", "object"), "umbrella": ("OMBRELLO", "object"), "handbag": ("BORSA", "object"),
    "tie": ("CRAVATTA", "object"), "suitcase": ("VALIGIA", "object"), "frisbee": ("FRISBEE", "object"),
    "skis": ("SCI", "object"), "snowboard": ("SNOWBOARD", "object"), "sports ball": ("PALLONE", "object"),
    "kite": ("AQUILONE", "object"), "baseball bat": ("MAZZA", "object"), "baseball glove": ("GUANTONE", "object"),
    "skateboard": ("SKATE", "object"), "surfboard": ("SURF", "object"), "tennis racket": ("RACCHETTA", "object"),
    "bottle": ("BOTTIGLIA", "object"), "wine glass": ("CALICE", "object"), "cup": ("TAZZA", "object"),
    "fork": ("FORCHETTA", "object"), "knife": ("COLTELLO", "object"), "spoon": ("CUCCHIAIO", "object"),
    "bowl": ("CIOTOLA", "object"), "banana": ("BANANA", "object"), "apple": ("MELA", "object"),
    "sandwich": ("PANINO", "object"), "orange": ("ARANCIA", "object"), "broccoli": ("BROCCOLI", "object"),
    "carrot": ("CAROTA", "object"), "hot dog": ("HOT DOG", "object"), "pizza": ("PIZZA", "object"),
    "donut": ("CIAMBELLA", "object"), "cake": ("TORTA", "object"), "chair": ("SEDIA", "object"),
    "couch": ("DIVANO", "object"), "potted plant": ("PIANTA", "object"), "bed": ("LETTO", "object"),
    "dining table": ("TAVOLO", "object"), "toilet": ("WC", "object"), "tv": ("TV", "object"),
    "laptop": ("PORTATILE", "object"), "mouse": ("MOUSE", "object"), "remote": ("TELECOMANDO", "object"),
    "keyboard": ("TASTIERA", "object"), "cell phone": ("TELEFONO", "object"), "microwave": ("MICROONDE", "object"),
    "oven": ("FORNO", "object"), "toaster": ("TOSTAPANE", "object"), "sink": ("LAVANDINO", "object"),
    "refrigerator": ("FRIGO", "object"), "book": ("LIBRO", "object"), "clock": ("OROLOGIO", "object"),
    "vase": ("VASO", "object"), "scissors": ("FORBICI", "object"), "teddy bear": ("PELUCHE", "object"),
    "hair drier": ("PHON", "object"), "toothbrush": ("SPAZZOLINO", "object"),
}

GROUPS = ("vehicle", "person", "animal", "street", "object")

# BGR for OpenCV (the phone page has its own palette)
GROUP_COLORS_BGR = {
    "vehicle": (255, 200, 60),    # cyan
    "person": (90, 170, 255),     # orange
    "animal": (120, 255, 140),    # green
    "street": (60, 60, 255),      # red
    "object": (255, 140, 200),    # violet
}

VEHICLES_WITH_MODELS = {"car", "truck"}  # make/model recognition is attempted for these


def label(name: str) -> str:
    return CLASSES.get(name, (name.upper(), "object"))[0]


def group(name: str) -> str:
    return CLASSES.get(name, (name.upper(), "object"))[1]
