#!/usr/bin/env python3
"""
Frontal Facial Harmony Calculator — Web Version (Flask)
"""

import os
import io
import math
import base64
from flask import Flask, render_template, request, jsonify
from PIL import Image, ImageDraw
import numpy as np

# ------------- mediapipe -------------
try:
    import mediapipe as mp
    MEDIAPIPE_AVAILABLE = True
except Exception:
    MEDIAPIPE_AVAILABLE = False
    print("WARNING: mediapipe not installed. Face detection will fail.")

app = Flask(__name__)

# ============== HARMONY CALCULATOR ==============

class FacialHarmonyCalculator:
    POINTS = {
        'Eye Separation Ratio (ESR)':       [12.20, 10.98,  6.59,  3.66, -10.98, -65.88, -97.5],
        'Facial Thirds':                    [19.83, 17.84,  9.91,  5.95,  -5.95, -11.90,  None],
        'Canthal Tilt':                     [12.35, 11.12,  6.18,  3.71,  -3.71,  -7.40,  None],
        'FWHR':                             [18.30, 16.47,  9.15,  5.49, -16.47, -49.41,   -85],
        'Jaw Frontal Angle':                [ 9.15,  8.24,  4.58,  2.75,  -4.58,  -9.15,   -15],
        'Cheekbone Setness':                [20,    10,     5,     2.5,    0,     -2.5,     -5],
        'Face Length (Total width/height)': [20,    10,     5,     2.5,    0,     -2.5,     -5],
        'Bigonial Width (Jaw Width)':       [20.59, 18.53, 10.29,  6.18, -18.53, -46.32,   -65],
        'Chin to Philtrum Ratio':           [12.96, 11.67,  6.48,  3.89,  -1.95,  -3.89,  None],
        'Neck Width':                       [19.06, 17.16,  9.53,  5.72, -17.16, -34.31,  None],
        'Mouth to Nose Ratio':              [12.35, 11.12,  6.18,  3.71,  -3.71,  -7.40,  None],
        'Midface Ratio':                    [11.90, 10.71,  5.95,  3.57,  -3.57,  -7.14,  None],
        'Eyebrow Setedness':                [19.83, 17.84,  9.91,  5.95,  -5.95, -11.90,  None],
        'Eye Spacing (One Eye Test)':       [12.20, 10.98,  6.59,  3.66, -10.98, -65.88,  None],
        'Eye Aspect Ratio':                 [18.30, 16.47,  9.15,  5.49,  -5.49, -10.98,  None],
        'Lower Lip to Upper Lip Ratio':     [ 5,     2.5,   1.25,  0,     -1.25,  -2.5,   None],
        'Deviation IAA to JFA':             [ 7.5,   3.75,  1.88,  0,     -1.88,  -3.75,  None],
        'Eyebrow Tilt':                     [10,     5,     2.5,   0,     -2.5,   -5,     None],
        'Bitemporal Width':                 [ 7.5,   3.75,  1.88,  0,     -1.88,  -3.75,  None],
        'Lower Third Proportion':           [ 5,     2.5,   1.25,  0,     -1.25,  -2.5,   None],
        'Ipsilateral Alar Angle':           [ 9.15,  4.58,  2.29,  0,      None,   None,  None],
    }
    MAX_POINTS = 275

    def __init__(self, gender='male'):
        self.gender = gender.lower()

    @staticmethod
    def _in_range(val, low, high, eps=1e-9):
        return (low - eps) <= val <= (high + eps)

    def _tier_leq(self, value, il, ih, thresholds):
        if self._in_range(value, il, ih):
            return 1
        dev = il - value if value < il else value - ih
        for i, th in enumerate(thresholds):
            if dev <= th + 1e-9:
                return i + 2
        return len(thresholds) + 2

    def get_eye_separation_ratio_tier(self, esr):
        esr_pct = esr * 100
        il, ih = (44.3, 47.7) if self.gender == 'male' else (45.0, 47.9)
        return self._tier_leq(esr_pct, il, ih, [0.5, 1.0, 1.5, 2.3, 2.5])

    def get_facial_thirds_tier(self, deviation_pct):
        abs_dev = abs(deviation_pct)
        if abs_dev <= 3:   return 1
        if abs_dev <= 4:   return 2
        if abs_dev <= 5:   return 3
        if abs_dev <= 6:   return 4
        if abs_dev <= 7:   return 5
        return 6

    def get_canthal_tilt_tier(self, angle):
        il, ih = (5, 8.5) if self.gender == 'male' else (6, 9.5)
        if self._in_range(angle, il, ih):
            return 1
        dev = il - angle if angle < il else angle - ih
        if dev <= 1.25 + 1e-9:   return 2
        if dev <= 2.99 + 1e-9:   return 3
        if 0 <= angle < il: return 4
        if -2 <= angle < 0: return 5
        return 6

    def get_fwhr_tier(self, fwhr):
        if self._in_range(fwhr, 1.9, 2.06):
            return 1
        dev = 1.9 - fwhr if fwhr < 1.9 else fwhr - 2.06
        if dev <= 0.07 + 1e-9:    return 2
        if dev <= 0.10 + 1e-9:    return 3
        if dev <= 0.12 + 1e-9:    return 4
        if (2.19 <= fwhr <= 2.23) or (1.70 <= fwhr <= 1.77):
            return 5
        if fwhr > 2.23:            return 6
        if fwhr >= 1.55:           return 7
        return 6

    def get_jaw_frontal_angle_tier(self, angle):
        il, ih = (84, 95) if self.gender == 'male' else (86, 97)
        return self._tier_leq(angle, il, ih, [3, 5, 10, 15, 20])

    def get_cheekbone_setness_tier(self, pct):
        if pct >= 81: return 1
        if pct >= 76: return 2
        if pct >= 70: return 3
        if pct >= 66: return 4
        if pct >= 60: return 5
        if pct >= 56: return 6
        return 7

    def get_face_length_tier(self, ratio):
        il, ih = (1.33, 1.38) if self.gender == 'male' else (1.29, 1.33)
        return self._tier_leq(ratio, il, ih, [0.05, 0.08, 0.10, 0.12, 0.16])

    def get_bigonial_width_tier(self, pct):
        il, ih = (85, 92) if self.gender == 'male' else (82, 89)
        return self._tier_leq(pct, il, ih, [2, 5, 7, 11, 16])

    def get_chin_to_philtrum_tier(self, ratio):
        il, ih = (2.05, 2.55) if self.gender == 'male' else (2.0, 2.5)
        return self._tier_leq(ratio, il, ih, [0.10, 0.25, 0.5, 1.0])

    def get_neck_width_tier(self, pct):
        if self.gender == 'male':
            if pct > 90: return 1
            dev = 90 - pct
        else:
            if 75 <= pct <= 85: return 1
            dev = 75 - pct if pct < 75 else pct - 85
        if dev <= 5:  return 2
        if dev <= 10: return 3
        if dev <= 15: return 4
        if dev <= 20: return 5
        return 6

    def get_mouth_to_nose_tier(self, ratio):
        il, ih = (1.38, 1.53) if self.gender == 'male' else (1.45, 1.67)
        return self._tier_leq(ratio, il, ih, [0.04, 0.08, 0.12, 0.16])

    def get_midface_ratio_tier(self, ratio):
        il, ih = (0.93, 1.01) if self.gender == 'male' else (1.0, 1.1)
        return self._tier_leq(ratio, il, ih, [0.02, 0.05, 0.08, 0.13])

    def get_eyebrow_setedness_tier(self, ratio):
        if self.gender == 'male':
            if ratio < 0.66:      return 1
            if ratio <= 0.95:     return 2
            if ratio <= 1.20:     return 3
            if ratio <= 1.50:     return 4
            if ratio <= 1.80:     return 5
            return 6
        else:
            if 0.40 <= ratio <= 0.85: return 1
            if ratio <= 1.20:         return 2
            if ratio <= 1.50:         return 3
            if ratio <= 1.80:         return 4
            if ratio <= 2.0:          return 5
            return 6

    def get_eye_spacing_tier(self, ratio):
        if 0.95 <= ratio <= 1.05:
            return 1
        dev = abs(ratio - 1.0)
        if dev <= 0.03 + 1e-9: return 2
        if dev <= 0.08 + 1e-9: return 3
        if dev <= 0.13 + 1e-9: return 4
        if dev <= 0.20 + 1e-9: return 5
        return 6

    def get_eye_aspect_ratio_tier(self, ratio):
        il, ih = (2.8, 3.6) if self.gender == 'male' else (2.5, 3.3)
        return self._tier_leq(ratio, il, ih, [0.2, 0.4, 0.6, 0.8])

    def get_lower_lip_ratio_tier(self, ratio):
        if 1.4 <= ratio <= 2.0:
            return 1
        dev = 1.4 - ratio if ratio < 1.4 else ratio - 2.0
        if dev <= 0.2 + 1e-9:  return 2
        if dev <= 0.4 + 1e-9:  return 3
        if dev <= 0.6 + 1e-9:  return 4
        if dev <= 0.8 + 1e-9:  return 5
        return 6

    def get_deviation_iaa_jfa_tier(self, deviation):
        abs_dev = abs(deviation)
        if abs_dev <= 5:   return 1
        if abs_dev <= 10:  return 2
        if abs_dev <= 15:  return 3
        if abs_dev <= 18:  return 4
        if abs_dev <= 20:  return 5
        return 6

    def get_eyebrow_tilt_tier(self, angle):
        il, ih = (5, 13) if self.gender == 'male' else (11, 19)
        if self._in_range(angle, il, ih):
            return 1
        dev = il - angle if angle < il else angle - ih
        if dev <= 5:       return 2
        if angle > ih and dev <= 10:  return 3
        if self.gender == 'female' and 3 <= angle <= 6: return 3
        if self.gender == 'male' and -3 <= angle <= 0:   return 4
        if self.gender == 'female' and 0 <= angle <= 3:  return 4
        if self.gender == 'male' and -5 <= angle <= -4:  return 5
        if self.gender == 'female' and -3 <= angle <= -1: return 5
        return 6

    def get_bitemporal_width_tier(self, pct):
        il, ih = (84, 95) if self.gender == 'male' else (79, 92)
        return self._tier_leq(pct, il, ih, [3, 5, 8, 13])

    def get_lower_third_tier(self, deviation_pct):
        abs_dev = abs(deviation_pct)
        if abs_dev <= 3: return 1
        if abs_dev <= 4: return 2
        if abs_dev <= 5: return 3
        if abs_dev <= 6: return 4
        if abs_dev <= 7: return 5
        return 6

    def get_ipsilateral_alar_angle_tier(self, angle):
        il, ih = (84, 95) if self.gender == 'male' else (86, 97)
        return self._tier_leq(angle, il, ih, [2, 5])

    def get_points(self, feature_name, tier):
        points_list = self.POINTS.get(feature_name)
        if not points_list:
            return 0
        tier_idx = tier - 1
        if tier_idx < 0 or tier_idx >= len(points_list):
            return 0
        val = points_list[tier_idx]
        return val if val is not None else 0

    def calculate_all(self, measurements):
        calculations = [
            ('Eye Separation Ratio (ESR)',       'esr',                   self.get_eye_separation_ratio_tier),
            ('Facial Thirds',                    'facial_thirds_deviation', self.get_facial_thirds_tier),
            ('Canthal Tilt',                     'canthal_tilt',          self.get_canthal_tilt_tier),
            ('FWHR',                             'fwhr',                  self.get_fwhr_tier),
            ('Jaw Frontal Angle',                'jaw_frontal_angle',     self.get_jaw_frontal_angle_tier),
            ('Cheekbone Setness',                'cheekbone_setness',     self.get_cheekbone_setness_tier),
            ('Face Length (Total width/height)', 'face_length_ratio',     self.get_face_length_tier),
            ('Bigonial Width (Jaw Width)',        'bigonial_width_pct',    self.get_bigonial_width_tier),
            ('Chin to Philtrum Ratio',           'chin_to_philtrum',      self.get_chin_to_philtrum_tier),
            ('Neck Width',                       'neck_width_pct',        self.get_neck_width_tier),
            ('Mouth to Nose Ratio',              'mouth_to_nose',         self.get_mouth_to_nose_tier),
            ('Midface Ratio',                    'midface_ratio',         self.get_midface_ratio_tier),
            ('Eyebrow Setedness',                'eyebrow_setedness',     self.get_eyebrow_setedness_tier),
            ('Eye Spacing (One Eye Test)',        'eye_spacing',           self.get_eye_spacing_tier),
            ('Eye Aspect Ratio',                 'eye_aspect_ratio',      self.get_eye_aspect_ratio_tier),
            ('Lower Lip to Upper Lip Ratio',     'lower_lip_ratio',       self.get_lower_lip_ratio_tier),
            ('Deviation IAA to JFA',             'deviation_iaa_jfa',     self.get_deviation_iaa_jfa_tier),
            ('Eyebrow Tilt',                     'eyebrow_tilt',          self.get_eyebrow_tilt_tier),
            ('Bitemporal Width',                 'bitemporal_width_pct',  self.get_bitemporal_width_tier),
            ('Lower Third Proportion',           'lower_third_deviation', self.get_lower_third_tier),
            ('Ipsilateral Alar Angle',           'ipsilateral_alar_angle',self.get_ipsilateral_alar_angle_tier),
        ]
        total_points = 0
        results = {}
        for feature_name, key, tier_func in calculations:
            if key in measurements:
                value = measurements[key]
                tier = tier_func(value)
                points = self.get_points(feature_name, tier)
                total_points += points
                results[feature_name] = {'value': value, 'tier': tier, 'points': points}
        harmony_score = (total_points / self.MAX_POINTS) * 100
        return {
            'total_points': total_points,
            'max_points': self.MAX_POINTS,
            'harmony_score': harmony_score,
            'harmony_score_10': harmony_score / 10,
            'details': results,
        }


# ============== LANDMARKS & GEOMETRY ==============

LANDMARKS = {
    'top_head':           10,
    'chin':              152,
    'glabella':          168,
    'subnasale':           2,
    'nose_tip':            1,
    'right_alar':        129,
    'left_alar':         358,
    'right_eye_outer':    33,
    'right_eye_inner':   133,
    'right_eye_top':     159,
    'right_eye_bottom':  145,
    'left_eye_outer':    263,
    'left_eye_inner':    362,
    'left_eye_top':      386,
    'left_eye_bottom':   374,
    'right_mouth_corner': 61,
    'left_mouth_corner': 291,
    'upper_lip_top':      13,
    'lips_center':        14,
    'lower_lip_bottom':   17,
    'under_lip':          18,
    'right_brow_inner':  105,
    'right_brow_outer':   46,
    'left_brow_inner':   334,
    'left_brow_outer':   336,
    'right_zygion':      116,
    'left_zygion':       345,
    'right_gonion':       58,
    'left_gonion':       288,
    'right_temple':      103,
    'left_temple':       332,
    'right_neck':        135,
    'left_neck':         364,
}

class Point:
    def __init__(self, x, y):
        self.x = x
        self.y = y

def _dist(landmarks, a, b):
    p1, p2 = landmarks[a], landmarks[b]
    return math.hypot(p1.x - p2.x, p1.y - p2.y)

def _dist_y(landmarks, a, b):
    return abs(landmarks[a].y - landmarks[b].y)

def _midpoint(landmarks, a, b):
    p1, p2 = landmarks[a], landmarks[b]
    return Point((p1.x + p2.x) / 2, (p1.y + p2.y) / 2)

def _dist_pts(p1, p2):
    return math.hypot(p1.x - p2.x, p1.y - p2.y)

def _tilt_angle(landmarks, a, b):
    p1, p2 = landmarks[a], landmarks[b]
    return math.degrees(math.atan2(p2.y - p1.y, p2.x - p1.x))

def _angle_between(landmarks, apex, a, b):
    ap = landmarks[apex]
    p1, p2 = landmarks[a], landmarks[b]
    v1 = (p1.x - ap.x, p1.y - ap.y)
    v2 = (p2.x - ap.x, p2.y - ap.y)
    mag1 = math.hypot(v1[0], v1[1])
    mag2 = math.hypot(v2[0], v2[1])
    if mag1 == 0 or mag2 == 0:
        return 0.0
    cosang = max(-1.0, min(1.0, (v1[0]*v2[0] + v1[1]*v2[1]) / (mag1 * mag2)))
    return math.degrees(math.acos(cosang))

def _pt(landmarks, name):
    return landmarks[name]


# ============== IMAGE PROCESSING ==============

def analyze_image(image_bytes, gender='male'):
    if not MEDIAPIPE_AVAILABLE:
        return None, "MediaPipe not installed on server"

    img = Image.open(io.BytesIO(image_bytes)).convert('RGB')
    w, h = img.size

    mp_face_mesh = mp.solutions.face_mesh
    face_mesh = mp_face_mesh.FaceMesh(
        static_image_mode=True,
        max_num_faces=1,
        refine_landmarks=True,
        min_detection_confidence=0.5
    )

    results = face_mesh.process(np.array(img))
    if not results.multi_face_landmarks:
        return None, "No face detected. Try another photo (frontal, good lighting)."

    lm = results.multi_face_landmarks[0].landmark
    landmarks = {}
    for name, idx in LANDMARKS.items():
        landmarks[name] = Point(lm[idx].x * w, lm[idx].y * h)

    # --- calculations ---
    face_width  = _dist(landmarks, 'right_zygion', 'left_zygion')
    face_height = _dist_y(landmarks, 'top_head', 'chin')
    if face_width == 0 or face_height == 0:
        return None, "Invalid face dimensions"

    pupil_right = _midpoint(landmarks, 'right_eye_outer', 'right_eye_inner')
    pupil_left  = _midpoint(landmarks, 'left_eye_outer',  'left_eye_inner')
    interpupillary = _dist_pts(pupil_right, pupil_left)
    esr = interpupillary / face_width

    upper_third  = _dist_y(landmarks, 'top_head', 'glabella')  / face_height * 100
    middle_third = _dist_y(landmarks, 'glabella', 'subnasale') / face_height * 100
    lower_third  = _dist_y(landmarks, 'subnasale', 'chin')     / face_height * 100
    facial_thirds_deviation = max(abs(upper_third-33), abs(middle_third-33), abs(lower_third-33))

    canthal_tilt = (_tilt_angle(landmarks, 'right_eye_inner', 'right_eye_outer') +
                    _tilt_angle(landmarks, 'left_eye_inner', 'left_eye_outer')) / 2

    midface_h = _dist_y(landmarks, 'glabella', 'subnasale')
    fwhr = face_width / midface_h if midface_h > 0 else 0

    jaw_frontal_angle = _angle_between(landmarks, 'chin', 'right_gonion', 'left_gonion')

    cheekbone_y = (_pt(landmarks, 'right_zygion').y + _pt(landmarks, 'left_zygion').y) / 2
    chin_y = _pt(landmarks, 'chin').y
    cheekbone_setness = ((chin_y - cheekbone_y) / face_height) * 100

    face_length_ratio = face_height / face_width

    bigonial_width     = _dist(landmarks, 'right_gonion', 'left_gonion')
    bigonial_width_pct = bigonial_width / face_width * 100

    lower_face_height = _dist_y(landmarks, 'subnasale', 'chin')
    philtrum_height   = _dist_y(landmarks, 'subnasale', 'upper_lip_top')
    chin_to_philtrum  = lower_face_height / philtrum_height if philtrum_height > 0 else 0

    neck_width     = _dist(landmarks, 'right_neck', 'left_neck')
    neck_width_pct = neck_width / bigonial_width * 100 if bigonial_width > 0 else 0

    mouth_width  = _dist(landmarks, 'right_mouth_corner', 'left_mouth_corner')
    nose_width   = _dist(landmarks, 'right_alar', 'left_alar')
    mouth_to_nose = mouth_width / nose_width if nose_width > 0 else 0

    midface_ratio = midface_h / nose_width if nose_width > 0 else 0

    eye_height_r   = _dist(landmarks, 'right_eye_top', 'right_eye_bottom')
    eye_height_l   = _dist(landmarks, 'left_eye_top',  'left_eye_bottom')
    brow_to_eye_r  = _dist_y(landmarks, 'right_brow_inner', 'right_eye_top')
    brow_to_eye_l  = _dist_y(landmarks, 'left_brow_inner',  'left_eye_top')
    eyebrow_setedness = (
        (brow_to_eye_r / eye_height_r if eye_height_r else 0) +
        (brow_to_eye_l / eye_height_l if eye_height_l else 0)
    ) / 2

    intercanthal = _dist(landmarks, 'right_eye_inner', 'left_eye_inner')
    eye_width_right = _dist(landmarks, 'right_eye_outer', 'right_eye_inner')
    eye_spacing = intercanthal / eye_width_right if eye_width_right > 0 else 0

    eye_width_left = _dist(landmarks, 'left_eye_outer', 'left_eye_inner')
    eye_aspect_ratio = (
        (eye_width_right / eye_height_r if eye_height_r else 0) +
        (eye_width_left  / eye_height_l if eye_height_l else 0)
    ) / 2

    upper_lip = _dist_y(landmarks, 'upper_lip_top', 'lips_center')
    lower_lip = _dist_y(landmarks, 'lips_center', 'lower_lip_bottom')
    lower_lip_ratio = lower_lip / upper_lip if upper_lip > 0 else 0

    ipsilateral_alar_angle = _angle_between(landmarks, 'subnasale', 'right_mouth_corner', 'left_mouth_corner')
    deviation_iaa_jfa = abs(ipsilateral_alar_angle - jaw_frontal_angle)

    eyebrow_tilt = (_tilt_angle(landmarks, 'right_brow_inner', 'right_brow_outer') +
                    _tilt_angle(landmarks, 'left_brow_inner', 'left_brow_outer')) / 2

    bitemporal_width_pct = _dist(landmarks, 'right_temple', 'left_temple') / face_width * 100
    lower_third_deviation = abs(lower_third - 33)

    measurements = {
        'esr': esr,
        'facial_thirds_deviation': facial_thirds_deviation,
        'canthal_tilt': canthal_tilt,
        'fwhr': fwhr,
        'jaw_frontal_angle': jaw_frontal_angle,
        'cheekbone_setness': cheekbone_setness,
        'face_length_ratio': face_length_ratio,
        'bigonial_width_pct': bigonial_width_pct,
        'chin_to_philtrum': chin_to_philtrum,
        'neck_width_pct': neck_width_pct,
        'mouth_to_nose': mouth_to_nose,
        'midface_ratio': midface_ratio,
        'eyebrow_setedness': eyebrow_setedness,
        'eye_spacing': eye_spacing,
        'eye_aspect_ratio': eye_aspect_ratio,
        'lower_lip_ratio': lower_lip_ratio,
        'deviation_iaa_jfa': deviation_iaa_jfa,
        'eyebrow_tilt': eyebrow_tilt,
        'bitemporal_width_pct': bitemporal_width_pct,
        'lower_third_deviation': lower_third_deviation,
        'ipsilateral_alar_angle': ipsilateral_alar_angle,
    }

    calc = FacialHarmonyCalculator(gender=gender)
    result = calc.calculate_all(measurements)

    # --- draw landmarks ---
    draw = ImageDraw.Draw(img)
    for name, pt in landmarks.items():
        r = 3
        draw.ellipse([pt.x-r, pt.y-r, pt.x+r, pt.y+r], fill='red', outline='white', width=1)

    buf = io.BytesIO()
    img.save(buf, format='PNG')
    buf.seek(0)
    img_b64 = base64.b64encode(buf.read()).decode('utf-8')

    return {'result': result, 'image': img_b64}, None


# ============== ROUTES ==============

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/analyze', methods=['POST'])
def analyze():
    if 'image' not in request.files:
        return jsonify({'error': 'No image uploaded'}), 400

    file = request.files['image']
    gender = request.form.get('gender', 'male')

    if file.filename == '':
        return jsonify({'error': 'Empty file'}), 400

    result, error = analyze_image(file.read(), gender)
    if error:
        return jsonify({'error': error}), 400

    return jsonify(result)

if __name__ == '__main__':
    port = int(os.environ.get('PORT', 5000))
    app.run(host='0.0.0.0', port=port, debug=True)