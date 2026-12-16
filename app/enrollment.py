"""Explicit photo-folder enrollment using the real SG1/SG2/SG3 modules."""
import hashlib
from pathlib import Path
from collections import Counter
from .common import atomic_json
from .models import Models, DEFAULT_RECOGNIZER

FORMATS = {'.jpg', '.jpeg', '.png', '.bmp', '.webp'}


def inventory(folder):
    from sg5_attendance.protocol import student_id
    root = Path(folder).expanduser().resolve()
    if not root.is_dir():
        raise ValueError('Student photo folder does not exist')
    photos = []
    # Either one directory per student or flat ID.jpg. Never infer IDs from faces.
    for entry in sorted(root.iterdir()):
        if entry.is_dir() and not entry.is_symlink():
            identity = student_id(entry.name)
            for path in sorted(entry.iterdir()):
                if path.is_file() and path.suffix.lower() in FORMATS:
                    photos.append((identity, path.resolve()))
        elif entry.is_file() and entry.suffix.lower() in FORMATS:
            photos.append((student_id(entry.stem), entry.resolve()))
        if len(photos) > 8192:
            raise ValueError('Too many photos; limit is 8192')
    if not photos:
        raise ValueError('No student photos found. Use student-ID folders containing JPG or PNG pictures.')
    if any(not path.is_relative_to(root) for _, path in photos):
        raise ValueError('A photo points outside the selected folder')
    counts = Counter(key for key, _ in photos)
    if len(counts) > 4096 or max(counts.values()) > 32:
        raise ValueError('Limit: 4096 students, 32 photos per student')
    return root, photos, counts


def import_folder(folder, workspace, status=None, stop_file=None, *, detector='scrfd', recognizer=None, quality_config=None):
    import cv2
    import numpy as np
    from sg2_face_quality.storage import load_artifact
    from sg3_recognition.gallery import enroll, Gallery
    root, photos, counts = inventory(folder)
    from .roster import photo_names
    names=photo_names(root,counts)
    workspace = Path(workspace)
    workspace.mkdir(parents=True, exist_ok=True)
    models = None
    accepted, samples, rejected = Counter(), [], []
    source_hashes = set()
    reasons = Counter()
    try:
        if quality_config is None:
            # Reference photos: the strict session gate (blur 80 / pitch 35)
            # rejected 7 of 20 CR28 students. This profile relaxes only blur and
            # pitch; detection, landmark and alignment checks stay on.
            from dataclasses import replace
            from sg2_face_quality.config import QualityConfig
            quality_config = replace(QualityConfig(), min_blur_variance=30., max_pitch_deg=45.)
        models = Models(workspace, detector=detector, quality_config=quality_config, recognizer=recognizer or DEFAULT_RECOGNIZER)
        for index, (identity, path) in enumerate(photos):
            if stop_file and Path(stop_file).exists():
                raise RuntimeError('Photo import cancelled; previous gallery retained')
            why = []
            size = path.stat().st_size
            if size > 16*1024*1024 or size == 0:
                why = ['photo_exceeds_16_mib' if size else 'unreadable_or_too_large']
            else:
                try:
                    image = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
                except cv2.error:
                    image = None
                if image is None or image.size > 16_000_000*3:
                    why = ['unreadable_or_too_large']
                else:
                    sg1, sg2 = models.detect_and_filter(image, index, index*100, 'photo-import')
                    if len(sg1['faces']) != 1:
                        why = ['expected_exactly_one_face']
                    elif not sg2['faces'][0]['accepted']:
                        why = sg2['faces'][0]['rejection_reasons']
                    else:
                        face = sg2['faces'][0]
                        tensor = load_artifact(face['tensor'], models.faces.root)
                        vector = models.embedder.embed(tensor[None])[0]
                        source_hash = hashlib.sha256(path.read_bytes()).hexdigest()
                        if (identity,source_hash) in source_hashes:
                            why = ['duplicate_photo']
                        else:
                            sample_id = hashlib.sha256(str(path.relative_to(root)).encode()).hexdigest()
                            samples.append((identity, sample_id, vector, source_hash))
                            source_hashes.add((identity,source_hash))
                            accepted[identity] += 1
            if why:
                reasons.update(why)
                if len(rejected) < 100:
                    rejected.append(dict(student_id=identity, file=str(path), reasons=why))
            if status:
                atomic_json(status, dict(state='importing', processed=index+1, total=len(photos),
                                          accepted=sum(accepted.values()), reasons=dict(reasons)))
        missing = sorted(set(counts)-set(accepted))
        report = dict(source_folder=str(root), detector=models.provenance, detector_config=models.detector_config,
                      recognition_provider=models.embedder.provider, recognizer=models.embedder.profile['name'],
                      photos=len(photos), accepted_photos=sum(accepted.values()),
                      students=dict(accepted), rejection_counts=dict(reasons), rejected_photos=rejected,
                      missing_students=missing)
        atomic_json(workspace/'import_report.json', report)
        if missing:
            raise ValueError('No acceptable single-face photo for: '+', '.join(missing[:10])+'. Check import_report.json for quality reasons.')
        gallery_path = workspace/'gallery.sqlite'
        enroll(gallery_path, models.embedder.profile, samples)
        gallery = Gallery.load(gallery_path, models.embedder.profile)
        result = dict(gallery=str(gallery_path.resolve()), gallery_digest=gallery.digest,
                      recognizer=models.embedder.profile['name'],
                      enrollment_detector=models.provenance, detector_config=models.detector_config,
                      source_folder=str(root), roster={identity:names[identity] for identity in gallery.ids},
                      students=len(gallery.ids), accepted_photos=len(samples), photo_counts=dict(accepted),
                      report=str((workspace/'import_report.json').resolve()))
        atomic_json(workspace/'library.json', result)
        return result
    finally:
        if models:
            models.close()
