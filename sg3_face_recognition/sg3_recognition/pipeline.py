"""SG-2 -> bounded batched embeddings -> open-set matches -> exact SG-4 contract."""
import time
import numpy as np
from .protocol import validate_input, validate_output, StreamOrder
from .storage import load_tensor, TensorUnavailable


class Pipeline:
    def __init__(self, embedder, gallery, config, artifact_root):
        if gallery.profile != embedder.profile:
            raise ValueError('Enrollment and inference profiles disagree')
        self.embedder, self.gallery, self.config, self.artifact_root = embedder, gallery, config, artifact_root
        self.order = StreamOrder()

    def process(self, message):
        started = time.perf_counter()
        validate_input(message)
        if len(message['faces']) > self.config.max_detections:
            raise ValueError('Frame exceeds SG-3/SG-4 detection capacity; configure upstream/downstream limits together')
        profile = self.embedder.profile
        normalization = message['normalization']
        if any(normalization[k] != profile[k] for k in ('size','color_space','layout','dtype','mean','std')):
            raise ValueError('SG-2 normalization differs from recognition model; configure SG-2 explicitly')
        for face in message['faces']:
            if face['accepted'] and face['alignment'] is not None and face['alignment']['template'] != profile['alignment']:
                raise ValueError('SG-2 alignment template differs from model')
        gap = self.order.observe(message)
        mock_blocked = message['processor']['mode'] == 'mock' and not self.config.allow_mock_input
        eligible = [] if mock_blocked else [i for i,f in enumerate(message['faces']) if f['accepted']]
        if len(eligible)*3*profile['size']**2*4 > self.config.max_tensor_mb*1024*1024:
            raise ValueError('One input frame exceeds the bounded tensor preload budget')
        output = {k:message[k] for k in ('schema_version','stream_id','frame_id','timestamp_ms')}
        output['detections'] = []
        details, tensors, positions = [], [], []
        load_start = time.perf_counter()
        for index, face in enumerate(message['faces']):
            x,y,w,h = face['bbox']
            output['detections'].append({'bbox':{'x':x,'y':y,'width':w,'height':h},
                                         'quality':face['quality'], 'student_id':None, 'similarity':0.})
            detail = {'face_index':face['face_index'], 'bbox':face['bbox'], 'quality':face['quality'],
                      'detection_confidence':face['detection_confidence'],'sg2_accepted':face['accepted'],
                      'sg2_rejection_reasons':face['rejection_reasons'],
                      'status':'skipped', 'reason':'quality_rejected', 'cosine':None, 'runner_up':None, 'margin':None}
            if face['accepted']:
                if mock_blocked:
                    detail['reason'] = 'mock_input_blocked'
                else:
                    try:
                        tensor = load_tensor(face['tensor'], self.artifact_root, profile)
                        tensors.append(tensor); positions.append(index)
                        detail['reason'] = 'pending'
                    except TensorUnavailable as error:
                        detail['reason'] = 'tensor_unavailable'
                        detail['error'] = str(error)
            details.append(detail)
        load_ms = (time.perf_counter()-load_start)*1000
        inference_ms = matching_ms = 0.
        batch_times = []
        for first in range(0,len(tensors),self.config.batch_size):
            indices = positions[first:first+self.config.batch_size]
            before = time.perf_counter()
            vectors = self.embedder.embed(np.stack(tensors[first:first+self.config.batch_size]))
            elapsed = (time.perf_counter()-before)*1000
            inference_ms += elapsed
            batch_times.append({'faces':len(indices),'ms':elapsed})
            before = time.perf_counter()
            matches = self.gallery.match(vectors, self.config.threshold, self.config.margin)
            matching_ms += (time.perf_counter()-before)*1000
            for index, vector, match in zip(indices, vectors, matches):
                detection = output['detections'][index]
                detection['student_id'] = match['student_id']
                detection['similarity'] = max(0., match['cosine']) if match['cosine'] is not None else 0.
                if self.config.emit_appearance:
                    detection['appearance'] = vector.tolist()
                details[index].update(match, status='known' if match['student_id'] != 'UNKNOWN' else 'unknown')
        validate_output(output)
        audit = {'module':'SG3', 'mode':'recognition', 'backend':self.embedder.backend,
                 'provider':getattr(self.embedder, 'provider', None),
                 'model':profile, 'gallery_digest':self.gallery.digest,
                 'policy':{'threshold':self.config.threshold,'margin':self.config.margin,'calibrated':False},
                 'stream_id':message['stream_id'],'frame_id':message['frame_id'], 'timestamp_ms':message['timestamp_ms'],
                 'input_gap':gap,'upstream_input_gap':message['input_gap'],'upstream_input_status':message['input_status'], 'faces':details,
                 'tensor_load_ms':load_ms,'inference_ms':inference_ms,'matching_ms':matching_ms,
                 'inference_batches':batch_times,'processing_ms':(time.perf_counter()-started)*1000}
        return output, audit


def mock_frame(index, stream='mock-sg3-demo', fps=10):
    detections = []
    for position, student, similarity in ((0,'DEMO-001',.95),(1,'UNKNOWN',.15),(2,None,0.)):
        detections.append({'bbox':{'x':30+position*130,'y':60,'width':80,'height':100},
                           'quality':.9,'student_id':student,'similarity':similarity})
    return validate_output({'schema_version':1,'stream_id':stream,'frame_id':index,
                            'timestamp_ms':round(index*1000/fps),'detections':detections})
