#include "tracking/json_io.hpp"
#include <algorithm>
#include <stdexcept>
#include <unordered_set>

namespace tracking {
namespace {
void fields(const nlohmann::json& j, const std::unordered_set<std::string>& allowed, const char* label) {
    if(!j.is_object()) throw std::invalid_argument(std::string(label)+" must be an object");
    for(auto it=j.begin();it!=j.end();++it) if(!allowed.count(it.key())) throw std::invalid_argument(std::string("unknown ")+label+" field: "+it.key());
}
std::int64_t integer(const nlohmann::json& j) {
    if(!j.is_number_integer() || (j.is_number_unsigned() && j.get<std::uint64_t>()>static_cast<std::uint64_t>(INT64_MAX)))
        throw std::invalid_argument("expected signed 64-bit integer");
    return j.get<std::int64_t>();
}
nlohmann::json bbox_json(const Box& b) { return {{"x",b.x},{"y",b.y},{"width",b.width},{"height",b.height}}; }
}
Frame parse_frame(const nlohmann::json& j,const Config& c) {
    fields(j,{"schema_version","stream_id","frame_id","timestamp_ms","detections"},"frame");
    Frame f;
    const auto version=integer(j.at("schema_version"));
    if(version!=1) throw std::invalid_argument("unsupported schema_version");
    f.stream_id=j.at("stream_id").get<std::string>();
    f.frame_id=integer(j.at("frame_id")); f.timestamp_ms=integer(j.at("timestamp_ms"));
    if(!j.at("detections").is_array()) throw std::invalid_argument("detections must be an array");
    if(j.at("detections").size()>static_cast<std::size_t>(c.max_detections)) throw std::invalid_argument("too many detections");
    for(const auto& v:j.at("detections")) {
        fields(v,{"bbox","quality","student_id","similarity","appearance"},"detection");
        const auto& b=v.at("bbox"); fields(b,{"x","y","width","height"},"bbox");
        Detection d; d.bbox={b.at("x").get<double>(),b.at("y").get<double>(),b.at("width").get<double>(),b.at("height").get<double>()};
        d.quality=v.at("quality").get<double>(); d.similarity=v.at("similarity").get<double>();
        if(!v.at("student_id").is_null()) d.student_id=v.at("student_id").get<std::string>();
        if(v.contains("appearance")) d.appearance=v.at("appearance").get<std::vector<double>>();
        f.detections.push_back(std::move(d));
    }
    validate_frame(f,c); return f;
}
Config parse_config(const nlohmann::json& j) {
    Config c;
    fields(j,{"association_algorithm","observation_noise_fraction","identity_max_idle_ms","min_track_hits","max_age_frames","max_age_ms","max_tentative_misses","max_lost_stationary_ms","stationary_max_motion","appearance_veto_overlap","max_tracks","max_detections","vote_window",
        "min_identity_votes","min_identity_weight","confirmation_ratio","min_vote_quality","min_vote_similarity","unknown_vote_weight","revoke_after_conflicts",
        "iou_weight","appearance_weight","identity_weight","min_iou","max_assignment_cost","mahalanobis_gate","max_appearance_distance",
        "max_recovery_appearance_distance","process_noise","measurement_noise","noise_reference_height","appearance_ema",
        "reentry_window_ms","max_reentry_records","reentry_appearance_distance"},"config");
#define INT_CONFIG(name) if(j.contains(#name)) { const auto v=integer(j.at(#name)); if(v<INT32_MIN || v>INT32_MAX) throw std::invalid_argument("configuration integer out of range"); c.name=static_cast<int>(v); }
#define REAL_CONFIG(name) if(j.contains(#name)) c.name=j.at(#name).get<double>();
    if(j.contains("association_algorithm")) c.association_algorithm=j.at("association_algorithm").get<std::string>();
    REAL_CONFIG(observation_noise_fraction) INT_CONFIG(identity_max_idle_ms)
    INT_CONFIG(min_track_hits) INT_CONFIG(max_age_frames) INT_CONFIG(max_age_ms) INT_CONFIG(max_tentative_misses) INT_CONFIG(max_lost_stationary_ms) REAL_CONFIG(stationary_max_motion) REAL_CONFIG(appearance_veto_overlap)
    INT_CONFIG(max_tracks) INT_CONFIG(max_detections) INT_CONFIG(vote_window) INT_CONFIG(min_identity_votes) INT_CONFIG(revoke_after_conflicts)
    REAL_CONFIG(min_identity_weight) REAL_CONFIG(confirmation_ratio) REAL_CONFIG(min_vote_quality) REAL_CONFIG(min_vote_similarity)
    REAL_CONFIG(unknown_vote_weight)
    REAL_CONFIG(iou_weight) REAL_CONFIG(appearance_weight) REAL_CONFIG(identity_weight) REAL_CONFIG(min_iou) REAL_CONFIG(max_assignment_cost)
    REAL_CONFIG(mahalanobis_gate) REAL_CONFIG(max_appearance_distance) REAL_CONFIG(process_noise) REAL_CONFIG(measurement_noise) REAL_CONFIG(appearance_ema)
    REAL_CONFIG(max_recovery_appearance_distance)
    REAL_CONFIG(noise_reference_height)
    INT_CONFIG(reentry_window_ms) INT_CONFIG(max_reentry_records) REAL_CONFIG(reentry_appearance_distance)
#undef INT_CONFIG
#undef REAL_CONFIG
    c.validate(); return c;
}
nlohmann::json to_json(const Result& r) {
    nlohmann::json tracks=nlohmann::json::array();
    for(const auto& t:r.tracks) tracks.push_back({{"track_id",t.track_id},{"student_id",t.student_id ? nlohmann::json(*t.student_id) : nlohmann::json(nullptr)},
        {"confidence",t.confidence},{"frames_seen",t.frames_seen},{"bbox",bbox_json(t.bbox)},{"state",t.state},{"identity_state",t.identity_state},
        {"observed",t.observed},{"first_seen_ms",t.first_seen_ms},{"last_seen_ms",t.last_seen_ms},{"missed_frames",t.missed_frames}});
    return {{"schema_version",1},{"stream_id",r.stream_id},{"frame_id",r.frame_id},{"timestamp_ms",r.timestamp_ms},
        {"tracks",std::move(tracks)},{"deleted_track_ids",r.deleted_track_ids},{"processing_ms",r.processing_ms}};
}
}

