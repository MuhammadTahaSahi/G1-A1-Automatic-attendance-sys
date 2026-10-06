"""Contract-valid ghost, wanderer, solid match and unknown observations."""

ROSTER = {'GHOST': 'Three-frame ghost', 'WANDERER': 'Returning student',
          'SOLID': 'Seated student', 'ABSENT': 'Unseen student'}


def track(track_id, student, hits, timestamp, first=0, confidence=.95, observed=True):
    return dict(track_id=track_id, student_id=student, confidence=confidence if student else 0.,
                frames_seen=hits, state='confirmed' if observed else 'lost',
                identity_state='confirmed' if student else 'pending', observed=observed,
                first_seen_ms=first, last_seen_ms=timestamp, missed_frames=0 if observed else 1,
                bbox=dict(x=20*track_id, y=50, width=60, height=80))


def frame(index, tracks=(), timestamp=None, deleted=(), stream='sg5-mock'):
    return dict(schema_version=1, stream_id=stream, frame_id=index,
                timestamp_ms=index*100 if timestamp is None else timestamp,
                processing_ms=.1, tracks=list(tracks), deleted_track_ids=list(deleted))


def scenarios():
    for index in range(530):
        timestamp = index*100 if index < 400 else index*100+300000
        tracks = [track(1, 'SOLID', index+1, timestamp)]
        if index < 3:
            tracks.append(track(2, 'GHOST', index+1, timestamp))
        if index < 70:
            tracks.append(track(3, 'WANDERER', index+1, timestamp))
        if index >= 400:
            tracks.append(track(5, 'WANDERER', index-399, timestamp, first=340000))
        if index < 10:
            tracks.append(track(4, None, index+1, timestamp))
        deleted = [2] if index == 3 else [4] if index == 10 else [3] if index == 70 else []
        yield frame(index, tracks, timestamp, deleted)
