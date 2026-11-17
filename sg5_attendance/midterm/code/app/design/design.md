The primary screen is implemented from concept.png (built-in ImageGen, ui-mockup).
Its brief specifies Attendance Studio, source selection, photo-folder enrollment,
five stage readouts, start/stop, evidence table and CSV export. All visible controls
and text are native React/CSS. There are no image-backed UI controls.

Tokens: true white page; #101827 text; #5b6678 secondary text; #d6dee8 separators;
#007a8d teal action; #ecf2f7 preview surface; 3px control radius. Segoe UI system
font, 34px title, 23px section headings, 16px labels/controls, 14px secondary text.
Header 58px; outer gutter 36px; setup rail 375px including its right gutter;
32px content gap. Open rail and table, one framed preview, no card grid.
Camera empty-state icon: outline, 4.5px stroke, rounded joins. Mobile stacks the
setup rail above preview and keeps the table scrollable inside its region.

Required operational states extend this same system: video-path or webcam-index
inputs, loading/disabled controls, import progress/errors, running/completed/failed
session status, and attendance evidence. Actual counters replace Waiting only
after a stage processes frames. The preview has no color overlay.
