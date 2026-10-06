import time
from .geometry import roi_bounds
from .protocol import validate_input, validate_output
from .storage import ArtifactCapacityError, FrameUnavailable, load_original


class Pipeline:
    def __init__(self, processor, store, frame_root):
        self.processor, self.store, self.frame_root = processor, store, frame_root
        self.provenance = {'mode': processor.mode,
            'landmark_model': getattr(processor.landmarker, 'model_name', 'custom') if processor.mode == 'quality' else None,
            'model_sha256': getattr(processor.landmarker, 'model_sha256', None) if processor.mode == 'quality' else None}

    def envelope(self, source, gap=0):
        config = self.processor.config
        return {'schema_version': 1, 'module': 'SG2', 'stream_id': source['stream_id'], 'frame_id': source['frame_id'],
                'timestamp_ms': source['timestamp_ms'], 'source_frame': source.get('frame'), 'input_status': 'ok', 'input_gap': gap,
                'processor': self.provenance, 'normalization': {'size': config.output_size, 'color_space': 'RGB',
                 'layout': 'CHW', 'dtype': 'float32', 'mean': list(config.tensor_mean), 'std': list(config.tensor_std),
                 'formula': '(RGB_pixel-mean)/std'}, 'faces': [], 'processing_ms': 0.}

    def process(self, source, gap=0, preview=None):
        started = time.perf_counter()
        validate_input(source)
        message = self.envelope(source, gap)
        try:
            image = load_original(source['frame'], self.frame_root)
        except FrameUnavailable:
            message['input_status'] = 'frame_unavailable'
            for index, face in enumerate(source['faces']):
                message['faces'].append({'face_index': index, 'bbox': face['bbox'],
                    'roi_bbox': list(roi_bounds(face['bbox'], source['frame']['width'], source['frame']['height'])),
                    'detection_confidence': face['confidence'], 'quality': 0., 'accepted': False,
                    'rejection_reasons': ['source_frame_unavailable'], 'metrics': None, 'score_components': None,
                    'pose': None, 'landmarks': None, 'alignment': None, 'aligned_face': None, 'tensor': None})
        else:
            pending = []
            pending_bytes = 0
            for index, face in enumerate(source['faces']):
                result, pair, roi = self.processor.process_face(image, face, index)
                if pair is not None:
                    pending_bytes += sum(array.nbytes for array in pair)+256
                    if pending_bytes > self.store.max_bytes or (len(pending)+1)*2 > self.store.max_files:
                        raise ArtifactCapacityError('One output frame exceeds the configured artifact quota')
                    pending.append((result, pair))
                if preview:
                    preview(message, result, roi, pair)
                message['faces'].append(result)
            if pending:
                groups, _ = self.store.put_batch([pair for _, pair in pending])
                for (result, _), descriptors in zip(pending, groups):
                    result['aligned_face'], result['tensor'] = descriptors
        message['processing_ms'] = (time.perf_counter()-started)*1000
        self.store.prune()
        return validate_output(message)
