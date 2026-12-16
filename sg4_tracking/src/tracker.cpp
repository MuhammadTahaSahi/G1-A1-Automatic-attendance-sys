#include "tracking/tracker.hpp"
#include "tracking/hungarian.hpp"
#include <Eigen/Cholesky>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <unordered_set>

namespace tracking {
namespace {
using Vec4 = Eigen::Matrix<double, 4, 1>;
using Mat4 = Eigen::Matrix<double, 4, 4>;
using Mat8 = Eigen::Matrix<double, 8, 8>;
Vec4 measurement(const Box& b) { return {b.x + b.width / 2, b.y + b.height / 2, b.width, b.height}; }
Box box(const Eigen::Matrix<double, 8, 1>& x) { return {x(0) - x(2)/2, x(1) - x(3)/2, x(2), x(3)}; }
std::vector<double> normalized(std::vector<double> a) {
    double norm = 0;
    for (double v : a) norm += v*v;
    norm = std::sqrt(norm);
    if (norm > 0) for (double& v : a) v /= norm;
    return a;
}
double cosine_distance(const std::vector<double>& a, const std::vector<double>& b) {
    double dot = 0;
    for (std::size_t i = 0; i < a.size(); ++i) dot += a[i]*b[i];
    return 1.0 - std::clamp(dot, -1.0, 1.0);
}
bool known(const std::optional<std::string>& id) { return id && *id != "UNKNOWN"; }
double noise_scale(double height, const Config& config) {
    const double scale = config.noise_reference_height > 0 ?
        std::max(1.0, height / config.noise_reference_height) : 1.0;
    return scale * scale;
}
}

void Config::validate() const {
    auto unit = [](double v) { return std::isfinite(v) && v >= 0 && v <= 1; };
    if ((association_algorithm!="legacy" && association_algorithm!="observation") ||
        !std::isfinite(observation_noise_fraction) || observation_noise_fraction<=0 || observation_noise_fraction>0.5 ||
        identity_max_idle_ms<1 || identity_max_idle_ms>60000 ||
        min_track_hits < 1 || max_age_frames < 1 || max_age_ms < 1 || max_tentative_misses < 0 ||
        max_tracks < 1 || max_tracks > 4096 || max_detections < 1 || max_detections > 4096 ||
        vote_window < 1 || vote_window > 10000 || min_identity_votes < 1 || min_identity_votes > vote_window ||
        revoke_after_conflicts < 1 || !std::isfinite(min_identity_weight) || min_identity_weight <= 0 ||
        min_identity_weight > vote_window || !unit(confirmation_ratio) || confirmation_ratio <= 0.5 ||
        !unit(min_vote_quality) || !unit(min_vote_similarity) || !unit(unknown_vote_weight) || !unit(iou_weight) || !unit(appearance_weight) ||
        !unit(identity_weight) || iou_weight + appearance_weight + identity_weight <= 0 || !unit(min_iou) ||
        !unit(max_assignment_cost) || !std::isfinite(mahalanobis_gate) || mahalanobis_gate <= 0 ||
        !std::isfinite(max_appearance_distance) || max_appearance_distance < 0 || max_appearance_distance > 2 ||
        !std::isfinite(max_recovery_appearance_distance) || max_recovery_appearance_distance < 0 ||
        max_recovery_appearance_distance > max_appearance_distance ||
        !std::isfinite(process_noise) || process_noise <= 0 || !std::isfinite(measurement_noise) || measurement_noise <= 0 ||
        !std::isfinite(noise_reference_height) || noise_reference_height < 0 || noise_reference_height > 1e7 ||
        !unit(appearance_ema) || appearance_ema <= 0 ||
        reentry_window_ms < 0 || reentry_window_ms > 600000 || max_reentry_records < 1 || max_reentry_records > 4096 ||
        !std::isfinite(reentry_appearance_distance) || reentry_appearance_distance < 0 ||
        reentry_appearance_distance > max_appearance_distance ||
        max_lost_stationary_ms < 0 || max_lost_stationary_ms > 600000 ||
        (max_lost_stationary_ms > 0 && (association_algorithm != "observation" || max_lost_stationary_ms < max_age_ms)) ||
        !std::isfinite(stationary_max_motion) || stationary_max_motion <= 0 || stationary_max_motion > 5 ||
        !unit(appearance_veto_overlap) || (appearance_veto_overlap > 0 && (association_algorithm != "observation" || appearance_veto_overlap < 0.3)))
        throw std::invalid_argument("invalid tracker configuration");
}
void validate_frame(const Frame& f, const Config& c) {
    if (f.schema_version != 1 || f.stream_id.empty() || f.stream_id.size() > 128 || f.frame_id < 0 || f.timestamp_ms < 0)
        throw std::invalid_argument("invalid frame metadata or unsupported schema_version");
    if (f.detections.size() > static_cast<std::size_t>(c.max_detections)) throw std::invalid_argument("too many detections");
    std::size_t dimensions = 0;
    for (const auto& d : f.detections) {
        const auto& b = d.bbox;
        if (!std::isfinite(b.x) || !std::isfinite(b.y) || !std::isfinite(b.width) || !std::isfinite(b.height) ||
            std::abs(b.x) > 1e7 || std::abs(b.y) > 1e7 || b.width <= 0 || b.height <= 0 || b.width > 1e7 || b.height > 1e7 ||
            !std::isfinite(d.quality) || d.quality < 0 || d.quality > 1 || !std::isfinite(d.similarity) || d.similarity < 0 || d.similarity > 1 ||
            (d.student_id && (d.student_id->empty() || d.student_id->size() > 128)))
            throw std::invalid_argument("invalid detection: bbox, quality, student_id, or similarity");
        if (!d.appearance.empty()) {
            if (d.appearance.size() > 4096 || (dimensions && dimensions != d.appearance.size())) throw std::invalid_argument("inconsistent appearance dimensions");
            dimensions = d.appearance.size();
            double norm = 0;
            for (double v : d.appearance) { if (!std::isfinite(v) || std::abs(v) > 1e6) throw std::invalid_argument("invalid appearance embedding"); norm += v*v; }
            if (norm <= 1e-12) throw std::invalid_argument("zero appearance embedding");
        }
    }
}
double intersection_over_union(const Box& a, const Box& b) {
    const double w = std::max(0.0, std::min(a.x+a.width, b.x+b.width) - std::max(a.x,b.x));
    const double h = std::max(0.0, std::min(a.y+a.height, b.y+b.height) - std::max(a.y,b.y));
    const double inter = w*h, uni = a.width*a.height + b.width*b.height - inter;
    return uni > 0 ? inter/uni : 0;
}
Tracker::Tracker(Config c) : config_(c) { config_.validate(); }
bool Tracker::retainable(const Track& t) const {
    // Only a settled, mostly motionless track (a seated student) qualifies.
    if(config_.max_lost_stationary_ms<=0 || !t.established || t.observations.size()<8) return false;
    const Box& last=t.observations.back().bbox;
    const double cx=last.x+last.width/2,cy=last.y+last.height/2,limit=config_.stationary_max_motion*last.height;
    for(const auto& o:t.observations)
        if(std::hypot(o.bbox.x+o.bbox.width/2-cx,o.bbox.y+o.bbox.height/2-cy)>limit) return false;
    return true;
}
bool Tracker::expired(const Track& t,const Frame& f) const {
    const std::int64_t ms=f.timestamp_ms-t.last_ms,frames=f.frame_id-t.last_frame;
    if(ms<=config_.max_age_ms && frames<=config_.max_age_frames) return false;
    if(!retainable(t)) return true;
    // Scale the frame budget with the time budget so frame-skipping streams
    // and full-rate streams retain for the same wall-clock duration.
    const double scale=static_cast<double>(config_.max_lost_stationary_ms)/config_.max_age_ms;
    return ms>config_.max_lost_stationary_ms || frames>static_cast<std::int64_t>(std::ceil(config_.max_age_frames*scale));
}
void Tracker::reset() { tracks_.clear(); retired_.clear(); last_frame_.reset(); last_timestamp_.reset(); stream_id_.clear(); /* IDs never reused in this process. */ }
void Tracker::predict(Track& t, double dt) const {
    Mat8 f = Mat8::Identity(), q = Mat8::Zero();
    f.topRightCorner<4,4>() = Mat4::Identity()*dt;
    const double noise = config_.process_noise * noise_scale(t.x(3), config_);
    // Continuous white acceleration model; elapsed time comes from the feed.
    for (int i = 0; i < 4; ++i) {
        q(i,i) = noise*dt*dt*dt/3;
        q(i,i+4) = q(i+4,i) = noise*dt*dt/2;
        q(i+4,i+4) = noise*dt;
    }
    t.x = f*t.x;
    t.x(2) = std::max(1.0, t.x(2)); t.x(3) = std::max(1.0, t.x(3));
    t.p = f*t.p*f.transpose()+q;
}
void Tracker::correct(Track& t, const Detection& d) const {
    const Mat4 r = Mat4::Identity()*config_.measurement_noise*noise_scale(t.x(3),config_)/std::max(0.1,d.quality);
    const Mat4 s = t.p.topLeftCorner<4,4>()+r;
    const Eigen::Matrix<double,8,4> k = s.ldlt().solve(t.p.leftCols<4>().transpose()).transpose();
    t.x += k*(measurement(d.bbox)-t.x.head<4>());
    Mat8 a = Mat8::Identity(); a.leftCols<4>() -= k;
    // Joseph update keeps covariance positive under numerical rounding.
    t.p = a*t.p*a.transpose()+k*r*k.transpose();
    t.p = (0.5*(t.p+t.p.transpose())).eval();
    t.x(2) = std::max(1.0,t.x(2)); t.x(3) = std::max(1.0,t.x(3));
}
double Tracker::cost(const Track& t, const Detection& d) const {
    const double invalid = std::numeric_limits<double>::infinity();
    // Inputs to this method are normalized once per frame, not once per pair.
    // Reject incompatible appearance before allocating/solving the motion gate.
    double appearance = -1;
    if (!t.appearance.empty() && !d.appearance.empty() && d.quality >= config_.min_vote_quality) {
        if (t.appearance.size() != d.appearance.size()) return invalid;
        appearance = cosine_distance(t.appearance,d.appearance);
        if (appearance > config_.max_appearance_distance) return invalid;
    }
    // Reliable appearance can bridge a disjoint prediction after an occlusion.
    // The motion gate still applies; geometry-only tracks require IoU. This also
    // permits initialization at low capture FPS, where adjacent boxes can be disjoint.
    // Both rejections are independent, so the cheap IoU test runs before the
    // 4x4 Mahalanobis solve; the accepted pairs and their costs are unchanged.
    const double iou = intersection_over_union(box(t.x),d.bbox);
    const bool recovery_appearance = appearance >= 0 && config_.appearance_weight > 0 &&
        appearance <= config_.max_recovery_appearance_distance;
    if (iou < config_.min_iou && !recovery_appearance) return invalid;
    const Vec4 delta = measurement(d.bbox)-t.x.head<4>();
    const Mat4 s = t.p.topLeftCorner<4,4>()+Mat4::Identity()*config_.measurement_noise*noise_scale(t.x(3),config_)/std::max(0.1,d.quality);
    const double distance = delta.dot(s.ldlt().solve(delta));
    if (!std::isfinite(distance) || distance > config_.mahalanobis_gate) return invalid;
    double sum = config_.iou_weight*(1-iou), weights = config_.iou_weight;
    if (appearance >= 0) { sum += config_.appearance_weight*(appearance/2); weights += config_.appearance_weight; }
    if (t.identity && known(d.student_id) && d.quality >= config_.min_vote_quality && d.similarity >= config_.min_vote_similarity) {
        sum += config_.identity_weight*(*t.identity == *d.student_id ? 0 : 1); weights += config_.identity_weight;
    }
    return weights > 0 ? sum/weights : invalid;
}
void Tracker::observe(Track& t, const Detection& d, const Frame& f) {
    if(config_.association_algorithm=="observation") {
        t.last_bbox=d.bbox;
        t.observations.push_back({d.bbox,f.timestamp_ms});
        while(t.observations.size()>16) t.observations.pop_front();
        t.observed_x=t.x; t.observed_p=t.p;
    }
    ++t.hits; t.last_ms=f.timestamp_ms; t.last_frame=f.frame_id;
    t.established = t.established || t.hits >= static_cast<std::uint64_t>(config_.min_track_hits);
    if (!d.appearance.empty() && d.quality >= config_.min_vote_quality) {
        t.appearance_ms=f.timestamp_ms;
        auto a = normalized(d.appearance);
        if (t.appearance.empty()) t.appearance = std::move(a);
        else if (t.appearance.size() == a.size()) {
            for (std::size_t i=0;i<a.size();++i) t.appearance[i]=(1-config_.appearance_ema)*t.appearance[i]+config_.appearance_ema*a[i];
            t.appearance=normalized(t.appearance);
        }
    }
    if (!d.student_id || d.quality < config_.min_vote_quality) return;
    const bool reliable = known(d.student_id) && d.similarity >= config_.min_vote_similarity;
    if(reliable && (!t.identity || *t.identity==*d.student_id)) t.last_known_ms=f.timestamp_ms;
    if(reliable && t.remembered && t.remembered->identity!=*d.student_id) t.remembered.reset();
    if (t.identity) {
        if (reliable && *t.identity != *d.student_id) ++t.conflicts;
        else if (reliable) t.conflicts=0;
        if (t.conflicts >= config_.revoke_after_conflicts) { t.identity.reset(); t.votes.clear(); t.conflicts=0; t.remembered.reset(); }
    }
    const std::string id = reliable ? *d.student_id : "UNKNOWN";
    t.votes.push_back({id,d.quality*(reliable ? d.similarity : config_.unknown_vote_weight)});
    while (t.votes.size() > static_cast<std::size_t>(config_.vote_window)) t.votes.pop_front();
    resolve_reentry(t,f.timestamp_ms);
}
double Tracker::identity_confidence(const Track& t) const {
    if (!t.identity) return 0;
    double support=0,total=0;
    for (const auto& v:t.votes) { total+=v.weight; if(v.id==*t.identity) support+=v.weight; }
    return total>0 ? support/total : 0;
}
void Tracker::confirm_identities() {
    std::unordered_set<std::string> owned;
    for (auto& t:tracks_) {
        if (t.identity && identity_confidence(t) < config_.confirmation_ratio) { t.identity.reset(); t.conflicts=0; t.remembered.reset(); }
        if(t.identity) owned.insert(*t.identity);
    }
    struct Candidate { std::size_t index; std::string id; double confidence,weight; };
    std::vector<Candidate> candidates;
    for(std::size_t i=0;i<tracks_.size();++i) {
        auto& t=tracks_[i]; if(t.identity || !t.established) continue;
        std::unordered_map<std::string,std::pair<double,int>> scores;
        double total=0;
        for(const auto& v:t.votes) { total+=v.weight; if(v.id!="UNKNOWN") { scores[v.id].first+=v.weight; ++scores[v.id].second; } }
        for(const auto& entry:scores) {
            const double confidence=total>0 ? entry.second.first/total : 0;
            if(entry.second.second>=config_.min_identity_votes && entry.second.first>=config_.min_identity_weight && confidence>=config_.confirmation_ratio)
                candidates.push_back({i,entry.first,confidence,entry.second.first});
        }
    }
    std::sort(candidates.begin(),candidates.end(),[&](const Candidate& a,const Candidate& b) {
        if(a.confidence!=b.confidence) return a.confidence>b.confidence;
        if(a.weight!=b.weight) return a.weight>b.weight;
        return tracks_[a.index].id<tracks_[b.index].id;
    });
    for(const auto& c:candidates) if(!owned.count(c.id) && !tracks_[c.index].identity) { tracks_[c.index].identity=c.id; owned.insert(c.id); }
}
void Tracker::retire(const Track& t) {
    if(config_.reentry_window_ms<=0 || !t.established || t.appearance.empty()) return;
    Evidence evidence;
    if(t.identity) evidence={*t.identity,t.votes,0};
    else if(t.remembered) evidence=*t.remembered;
    else return;
    evidence.last_ms=t.last_ms;
    // One memory per student; the newest retirement replaces older evidence.
    retired_.erase(std::remove_if(retired_.begin(),retired_.end(),[&](const Retired& r) {
        return r.evidence.identity==evidence.identity;
    }),retired_.end());
    retired_.push_back({std::move(evidence),t.appearance});
    while(retired_.size()>static_cast<std::size_t>(config_.max_reentry_records)) retired_.pop_front();
}
void Tracker::match_reentries(std::int64_t now) {
    if(config_.reentry_window_ms<=0) return;
    std::unordered_set<std::string> owned;
    for(const auto& t:tracks_) { if(t.identity) owned.insert(*t.identity); if(t.reentry) owned.insert(t.reentry->identity); }
    retired_.erase(std::remove_if(retired_.begin(),retired_.end(),[&](const Retired& r) {
        return owned.count(r.evidence.identity)!=0 || now-r.evidence.last_ms>config_.reentry_window_ms;
    }),retired_.end());
    if(retired_.empty()) return;
    // Unidentified tracks are compared only on frames with a fresh embedding,
    // at most min_track_hits times, so sparse recognition still gets a chance
    // but no face is retried indefinitely. A track that already overlapped the
    // retired one in time is a different person.
    std::vector<std::size_t> rows;
    for(std::size_t i=0;i<tracks_.size();++i) {
        auto& t=tracks_[i];
        if(!t.identity && !t.reentry && t.appearance_ms==now && t.reentry_attempts<config_.min_track_hits) {
            ++t.reentry_attempts; rows.push_back(i);
        }
    }
    if(rows.empty()) return;
    std::vector<std::vector<double>> costs(rows.size(),std::vector<double>(retired_.size()));
    for(std::size_t i=0;i<rows.size();++i) for(std::size_t j=0;j<retired_.size();++j) {
        const auto& t=tracks_[rows[i]]; const auto& r=retired_[j];
        costs[i][j]=t.first_ms>r.evidence.last_ms && t.appearance.size()==r.appearance.size() ?
            cosine_distance(t.appearance,r.appearance) : std::numeric_limits<double>::infinity();
    }
    const auto selected=assign(costs,config_.reentry_appearance_distance);
    std::vector<bool> consumed(retired_.size(),false);
    for(std::size_t i=0;i<rows.size();++i) if(selected[i]>=0) {
        const auto j=static_cast<std::size_t>(selected[i]);
        auto& t=tracks_[rows[i]]; t.reentry=retired_[j].evidence; consumed[j]=true;
        t.reentry_attempts=config_.min_track_hits;
        resolve_reentry(t,now);
    }
    std::deque<Retired> kept;
    for(std::size_t j=0;j<retired_.size();++j) if(!consumed[j]) kept.push_back(std::move(retired_[j]));
    retired_=std::move(kept);
}
void Tracker::resolve_reentry(Track& t,std::int64_t now) const {
    if(!t.reentry) return;
    if(now-t.reentry->last_ms>config_.reentry_window_ms) { t.reentry.reset(); return; }
    // Appearance alone never restores an identity: the new track's own reliable
    // recognitions must agree, and any reliable disagreement discards the memory.
    bool agree=false;
    for(const auto& v:t.votes) if(v.id!="UNKNOWN") {
        if(v.id!=t.reentry->identity) { t.reentry.reset(); return; }
        agree=true;
    }
    if(!agree) return;
    // Memory supplies at most the supporting votes a fresh track is missing,
    // so it cannot outweigh later fresh UNKNOWN or low-similarity evidence.
    std::deque<Vote> votes;
    for(const auto& v:t.reentry->votes) if(v.id==t.reentry->identity) votes.push_back(v);
    while(votes.size()>static_cast<std::size_t>(config_.min_identity_votes-1)) votes.pop_front();
    votes.insert(votes.end(),t.votes.begin(),t.votes.end());
    while(votes.size()>static_cast<std::size_t>(config_.vote_window)) votes.pop_front();
    t.votes=std::move(votes); t.reentry.reset();
}
Result Tracker::update(const Frame& f) {
    const auto start=std::chrono::steady_clock::now();
    validate_frame(f,config_);
    if(last_frame_ && (f.frame_id<=*last_frame_ || f.timestamp_ms<=*last_timestamp_ || f.stream_id!=stream_id_))
        throw std::invalid_argument("frame IDs and timestamps must increase; one tracker accepts one stream (reset on a new session)");
    // Reject embedding changes before any state mutation.
    std::size_t dim=0;
    for(const auto& t:tracks_) if(!t.appearance.empty()) { dim=t.appearance.size(); break; }
    for(const auto& d:f.detections) if(dim && !d.appearance.empty() && d.appearance.size()!=dim)
        throw std::invalid_argument("appearance dimensions changed within the stream");
    Result out; out.stream_id=f.stream_id; out.frame_id=f.frame_id; out.timestamp_ms=f.timestamp_ms;
    const double dt=last_timestamp_ ? (f.timestamp_ms-*last_timestamp_)/1000.0 : 0;
    current_ms_=f.timestamp_ms;
    tracks_.erase(std::remove_if(tracks_.begin(),tracks_.end(),[&](const Track& t) {
        const bool gone=expired(t,f);
        if(gone) { out.deleted_track_ids.push_back(t.id); retire(t); }
        return gone;
    }),tracks_.end());
    for(auto& t:tracks_) predict(t,dt);
    auto detections=f.detections;
    for(auto& d:detections) if(!d.appearance.empty()) d.appearance=normalized(std::move(d.appearance));
    std::vector<int> matches(tracks_.size(),-1);
    if(config_.association_algorithm=="legacy") {
        std::vector<std::vector<double>> costs(tracks_.size(),std::vector<double>(detections.size()));
        for(std::size_t i=0;i<tracks_.size();++i) for(std::size_t j=0;j<detections.size();++j) costs[i][j]=cost(tracks_[i],detections[j]);
        matches=assign(costs,config_.max_assignment_cost);
    } else {
        // Fresh tracks take priority over stale predictions; lost established
        // tracks recover next, and lost tentative tracks cannot steal either.
        std::vector<bool> assigned(detections.size(),false);
        for(int pass=0;pass<3;++pass) {
            std::vector<std::size_t> rows,columns;
            for(std::size_t i=0;i<tracks_.size();++i) {
                const bool fresh=last_frame_ && tracks_[i].last_frame==*last_frame_;
                if((pass==0 && fresh) || (pass==1 && !fresh && tracks_[i].established) || (pass==2 && !fresh && !tracks_[i].established)) rows.push_back(i);
            }
            for(std::size_t j=0;j<detections.size();++j) if(!assigned[j]) columns.push_back(j);
            if(rows.empty() || columns.empty()) continue;
            std::vector<std::vector<double>> costs(rows.size(),std::vector<double>(columns.size()));
            for(std::size_t i=0;i<rows.size();++i) for(std::size_t j=0;j<columns.size();++j)
                costs[i][j]=observation_cost(tracks_[rows[i]],detections[columns[j]]);
            const auto selected=assign(costs,config_.max_assignment_cost);
            for(std::size_t i=0;i<rows.size();++i) if(selected[i]>=0) {
                const auto j=columns[static_cast<std::size_t>(selected[i])];
                matches[rows[i]]=static_cast<int>(j); assigned[j]=true;
            }
        }
    }
    std::vector<bool> used(f.detections.size(),false);
    for(std::size_t i=0;i<tracks_.size();++i) if(matches[i]>=0) {
        const auto j=static_cast<std::size_t>(matches[i]); used[j]=true;
        if(config_.association_algorithm=="observation") observation_correct(tracks_[i],f.detections[j],f);
        else correct(tracks_[i],f.detections[j]);
        observe(tracks_[i],f.detections[j],f);
    }
    tracks_.erase(std::remove_if(tracks_.begin(),tracks_.end(),[&](const Track& t) {
        const bool expired=!t.established && f.frame_id-t.last_frame>config_.max_tentative_misses;
        if(expired) out.deleted_track_ids.push_back(t.id);
        return expired;
    }),tracks_.end());
    // At capacity, current observations take priority over unobserved history.
    // Never evict a track matched in this frame. Emit the usual deletion event.
    const auto new_count=static_cast<std::size_t>(std::count(used.begin(),used.end(),false));
    const auto free_count=static_cast<std::size_t>(config_.max_tracks)-tracks_.size();
    if(new_count>free_count) {
        std::vector<const Track*> candidates;
        for(const auto& t:tracks_) if(t.last_frame!=f.frame_id) candidates.push_back(&t);
        std::sort(candidates.begin(),candidates.end(),[](const Track* a,const Track* b) {
            if(a->established!=b->established) return !a->established;
            if(a->last_ms!=b->last_ms) return a->last_ms<b->last_ms;
            if(a->hits!=b->hits) return a->hits<b->hits;
            return a->id<b->id;
        });
        std::unordered_set<std::uint64_t> evicted;
        for(std::size_t i=0;i<std::min(new_count-free_count,candidates.size());++i) {
            evicted.insert(candidates[i]->id); out.deleted_track_ids.push_back(candidates[i]->id); retire(*candidates[i]);
        }
        tracks_.erase(std::remove_if(tracks_.begin(),tracks_.end(),[&](const Track& t) {
            return evicted.count(t.id)!=0;
        }),tracks_.end());
    }
    for(std::size_t j=0;j<f.detections.size();++j) if(!used[j] && tracks_.size()<static_cast<std::size_t>(config_.max_tracks)) {
        Track t; t.id=next_id_++; t.x.setZero(); t.x.head<4>()=measurement(f.detections[j].bbox);
        t.p=Mat8::Identity()*100*noise_scale(t.x(3),config_); t.p.bottomRightCorner<4,4>()*=100;
        t.first_ms=f.timestamp_ms;
        observe(t,f.detections[j],f); tracks_.push_back(std::move(t));
    }
    match_reentries(f.timestamp_ms);
    if(config_.association_algorithm=="observation") for(auto& t:tracks_) {
        // Geometry recovery must not refresh old identity evidence on its own.
        if(t.last_known_ms<0 || f.timestamp_ms-t.last_known_ms>config_.identity_max_idle_ms) {
            // Staleness is not contradiction; keep the evidence for re-entry memory.
            if(t.identity && config_.reentry_window_ms>0) t.remembered=Evidence{*t.identity,t.votes,t.last_ms};
            t.identity.reset(); t.votes.clear(); t.conflicts=0;
        }
    }
    confirm_identities();
    for(const auto& t:tracks_) {
        TrackOutput o; o.track_id=t.id; o.student_id=t.identity; o.confidence=identity_confidence(t); o.frames_seen=t.hits; o.bbox=box(t.x);
        o.observed=t.last_frame==f.frame_id; o.state=!t.established ? "tentative" : (o.observed ? "confirmed" : "lost");
        if(o.observed && config_.association_algorithm=="observation") o.bbox=t.last_bbox;
        o.identity_state=t.identity ? "confirmed" : "pending"; o.first_seen_ms=t.first_ms; o.last_seen_ms=t.last_ms; o.missed_frames=f.frame_id-t.last_frame;
        out.tracks.push_back(std::move(o));
    }
    stream_id_=f.stream_id; last_frame_=f.frame_id; last_timestamp_=f.timestamp_ms;
    out.processing_ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();
    return out;
}
}
