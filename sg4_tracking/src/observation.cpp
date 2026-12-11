// Observation-based face association. Inspired by OC-SORT's last-observation
// recovery/re-update; this is our implementation, not the full OC-SORT algorithm.
#include "tracking/tracker.hpp"
#include <Eigen/Cholesky>
#include <algorithm>
#include <cmath>
#include <limits>

namespace tracking {
namespace {
using Vec4=Eigen::Matrix<double,4,1>;
using Mat4=Eigen::Matrix<double,4,4>;
using Mat8=Eigen::Matrix<double,8,8>;
Vec4 measured(const Box& b) { return {b.x+b.width/2,b.y+b.height/2,b.width,b.height}; }
Box bounds(const Eigen::Matrix<double,8,1>& x) { return {x(0)-x(2)/2,x(1)-x(3)/2,x(2),x(3)}; }
double appearance_distance(const std::vector<double>& a,const std::vector<double>& b) {
    double dot=0; for(std::size_t i=0;i<a.size();++i) dot+=a[i]*b[i];
    return 1-std::clamp(dot,-1.0,1.0);
}
}

Mat4 Tracker::observation_noise(const Box& b) const {
    // Face-box jitter grows with image scale, and box size changes more than
    // center position during head turns. Recognition quality is not localization
    // confidence: rejected SG2 faces still have usable detector geometry.
    const double scale=config_.noise_reference_height>0 ? std::max(1.0,b.height/config_.noise_reference_height) : 1.0;
    const double floor=config_.measurement_noise*scale*scale;
    const double sx=config_.observation_noise_fraction*b.width,sy=config_.observation_noise_fraction*b.height;
    Mat4 r=Mat4::Zero();
    r.diagonal()<<floor+sx*sx,floor+sy*sy,floor+4*sx*sx,floor+4*sy*sy;
    return r;
}

double Tracker::observation_cost(const Track& t,const Detection& d) const {
    const double invalid=std::numeric_limits<double>::infinity();
    double appearance=-1;
    const double last_iou=intersection_over_union(t.last_bbox,d.bbox);
    if(!t.appearance.empty() && !d.appearance.empty() && d.quality>=config_.min_vote_quality) {
        if(t.appearance.size()!=d.appearance.size()) return invalid;
        appearance=appearance_distance(t.appearance,d.appearance);
        if(appearance>config_.max_appearance_distance) {
            const bool rival=t.identity && d.student_id && *d.student_id!="UNKNOWN" &&
                d.similarity>=config_.min_vote_similarity && *d.student_id!=*t.identity;
            const bool same_place=config_.appearance_veto_overlap>0 && last_iou>=config_.appearance_veto_overlap &&
                current_ms_-t.last_ms<=config_.identity_max_idle_ms;
            if(rival || !same_place) return invalid;
        }
    }
    const Vec4 candidate=measured(d.bbox),last=measured(t.last_bbox);
    const double width_ratio=d.bbox.width/t.last_bbox.width,height_ratio=d.bbox.height/t.last_bbox.height;
    const double center_distance=std::hypot((candidate(0)-last(0))/std::max(d.bbox.width,t.last_bbox.width),
                                          (candidate(1)-last(1))/std::max(d.bbox.height,t.last_bbox.height));
    // Bounded OCR-style fallback bridges a drifted prediction only near the last
    // real observation. Strong contradictory appearance is already gated above.
    const bool recover=last_iou>=0.2 && center_distance<=0.65 &&
        width_ratio>=0.5 && width_ratio<=2 && height_ratio>=0.5 && height_ratio<=2;
    const bool strong_appearance=config_.appearance_weight>0 && appearance>=0 && appearance<=config_.max_recovery_appearance_distance;
    // Time since the last real observation, measured at the frame being
    // associated (the previous frame's time under-counted it by one interval,
    // which matters when the pipeline skips frames).
    const double elapsed=std::max(0.0,(current_ms_-t.last_ms)/1000.0);
    // A drifted Kalman prediction alone cannot transport an unrecognized face
    // to a remote false-positive box. Allow bounded real movement and scale
    // change; strong appearance remains the route for disjoint recovery.
    if(!strong_appearance && (center_distance>std::max(0.65,4*elapsed) ||
        width_ratio<0.4 || width_ratio>2.5 || height_ratio<0.4 || height_ratio>2.5)) return invalid;
    // A track kept beyond max_age_ms by stationary retention may resume only
    // next to its last real box; appearance alone cannot move it elsewhere.
    if(current_ms_-t.last_ms>config_.max_age_ms && !recover) return invalid;
    const Box predicted=bounds(t.x);
    const double iou=intersection_over_union(predicted,d.bbox);
    if(iou<config_.min_iou && !strong_appearance && !recover) return invalid;
    // Cheap geometric rejections run first; the 4x4 solve is only needed when
    // the bounded last-observation fallback does not already admit the pair.
    if(!recover) {
        const Vec4 delta=candidate-t.x.head<4>();
        const Mat4 s=t.p.topLeftCorner<4,4>()+observation_noise(d.bbox);
        const double distance=delta.dot(s.ldlt().solve(delta));
        if(!std::isfinite(distance) || distance>config_.mahalanobis_gate) return invalid;
    }
    double sum=config_.iou_weight*(1-std::max(iou,last_iou)),weights=config_.iou_weight;
    if(appearance>=0) { sum+=config_.appearance_weight*(appearance/2); weights+=config_.appearance_weight; }
    if(t.identity && d.student_id && *d.student_id!="UNKNOWN" && d.quality>=config_.min_vote_quality && d.similarity>=config_.min_vote_similarity) {
        sum+=config_.identity_weight*(*t.identity==*d.student_id ? 0:1); weights+=config_.identity_weight;
    }
    // Use a time-spanning observed displacement rather than noisy adjacent-frame
    // Kalman velocity. Ignore direction when movement is too small to measure.
    if(t.observations.size()>1) {
        const auto& first=t.observations.front();
        const Vec4 direction=last-measured(first.bbox),next=candidate-last;
        const double length=direction.head<2>().norm(),step=next.head<2>().norm();
        if(t.last_ms-first.ms>=150 && length>0.2*t.last_bbox.height && step>0.05*t.last_bbox.height) {
            const double cosine=std::clamp(direction.head<2>().dot(next.head<2>())/(length*step),-1.0,1.0);
            sum+=0.08*(1-cosine)/2; weights+=0.08;
        }
    }
    return weights>0 ? sum/weights:invalid;
}

void Tracker::observation_measurement_update(Track& t,const Detection& d) const {
    const Mat4 r=observation_noise(d.bbox),s=t.p.topLeftCorner<4,4>()+r;
    const Eigen::Matrix<double,8,4> k=s.ldlt().solve(t.p.leftCols<4>().transpose()).transpose();
    t.x+=k*(measured(d.bbox)-t.x.head<4>());
    Mat8 a=Mat8::Identity();a.leftCols<4>()-=k;
    t.p=a*t.p*a.transpose()+k*r*k.transpose();
    t.p=(0.5*(t.p+t.p.transpose())).eval();
    t.x(2)=std::max(1.0,t.x(2));t.x(3)=std::max(1.0,t.x(3));
}

void Tracker::observation_correct(Track& t,const Detection& d,const Frame& f) const {
    const bool gap=last_frame_ && t.last_frame<*last_frame_;
    if(gap && !t.observations.empty()) {
        // Freeze/restore the state at the last actual detection, then repair
        // velocity/covariance along a bounded virtual path to the new one.
        // Virtual updates never become identity votes or attendance observations.
        t.x=t.observed_x;t.p=t.observed_p;
        const Vec4 from=measured(t.last_bbox),to=measured(d.bbox);
        const double elapsed=(f.timestamp_ms-t.last_ms)/1000.0;
        const int steps=std::clamp(static_cast<int>(std::ceil(elapsed/0.1)),1,8);
        for(int i=1;i<=steps;++i) {
            predict(t,elapsed/steps);
            Detection interpolated=d; const Vec4 v=from+(to-from)*(static_cast<double>(i)/steps);
            interpolated.bbox={v(0)-v(2)/2,v(1)-v(3)/2,v(2),v(3)};
            observation_measurement_update(t,interpolated);
        }
    } else observation_measurement_update(t,d);
}
}
