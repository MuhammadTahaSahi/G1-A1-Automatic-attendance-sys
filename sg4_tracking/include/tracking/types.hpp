#pragma once
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace tracking {
struct Box { double x{}, y{}, width{}, height{}; };
struct Detection {
    Box bbox;
    double quality{1.0};
    std::optional<std::string> student_id; // null = recognition not run; UNKNOWN = rejection
    double similarity{};
    std::vector<double> appearance;
};
struct Frame {
    int schema_version{1};
    std::string stream_id{"classroom-01"};
    std::int64_t frame_id{};
    std::int64_t timestamp_ms{};
    std::vector<Detection> detections;
};
struct TrackOutput {
    std::uint64_t track_id{};
    std::optional<std::string> student_id;
    double confidence{};
    std::uint64_t frames_seen{};
    Box bbox;
    std::string state;
    std::string identity_state;
    bool observed{};
    std::int64_t first_seen_ms{}, last_seen_ms{}, missed_frames{};
};
struct Result {
    std::string stream_id;
    std::int64_t frame_id{}, timestamp_ms{};
    std::vector<TrackOutput> tracks;
    std::vector<std::uint64_t> deleted_track_ids;
    double processing_ms{};
};
struct Config {
    // Preserve the original algorithm unless an alternative is explicitly selected.
    std::string association_algorithm{"legacy"};
    double observation_noise_fraction{0.08};
    int identity_max_idle_ms{1500};
    int min_track_hits{3};
    int max_age_frames{30};
    int max_age_ms{1500};
    int max_tentative_misses{1};
    // Seated students drop out of detection (head down, turned, briefly
    // occluded) for longer than max_age_ms. 0 keeps the original lifetime.
    // When positive (observation algorithm only), an established track whose
    // recent real observations stayed within stationary_max_motion box heights
    // may remain lost up to this long and resume only at its last real
    // position. Identity evidence still expires after identity_max_idle_ms, so
    // retention keeps the track ID, never attendance evidence.
    int max_lost_stationary_ms{0};
    // Low-resolution classroom faces give unstable embeddings: the same seated
    // student often differs by cosine distance >0.65 between adjacent frames,
    // so the hard appearance veto splits tracks. 0 keeps the veto everywhere.
    // When positive (observation algorithm only), the veto is waived for a
    // detection overlapping the track's last real box by at least this IoU
    // within identity_max_idle_ms, unless that detection is a reliable
    // recognition of a different student than the track's confirmed identity.
    // Appearance distance still contributes to the assignment cost.
    double appearance_veto_overlap{0.0};
    double stationary_max_motion{0.5};
    int max_tracks{256};
    int max_detections{256};
    int vote_window{30};
    int min_identity_votes{5};
    double min_identity_weight{3.0};
    double confirmation_ratio{0.8};
    double min_vote_quality{0.5};
    double min_vote_similarity{0.65};
    double unknown_vote_weight{1.0}; // Explicit unknown penalty; 1.0 keeps the original behaviour.
    int revoke_after_conflicts{4};
    double iou_weight{0.5};
    double appearance_weight{0.35};
    double identity_weight{0.15};
    double min_iou{0.01};
    double max_assignment_cost{0.8};
    double mahalanobis_gate{18.47};
    double max_appearance_distance{0.65};
    double max_recovery_appearance_distance{0.25};
    double process_noise{80.0};
    double measurement_noise{4.0};
    // Pixel covariance scales above this box height. Zero replays legacy noise.
    double noise_reference_height{64.0};
    double appearance_ema{0.2};
    // Re-entry memory; zero disables it. An expired track's confirmed identity
    // evidence can seed a new appearance-matched track after fresh agreement.
    int reentry_window_ms{0};
    int max_reentry_records{64};
    double reentry_appearance_distance{0.25};
    void validate() const;
};
double intersection_over_union(const Box& a, const Box& b);
void validate_frame(const Frame& frame, const Config& config);
} // namespace tracking

