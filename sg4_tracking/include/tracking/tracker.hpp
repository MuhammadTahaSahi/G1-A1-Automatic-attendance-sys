#pragma once
#include "tracking/types.hpp"
#include <Eigen/Core>
#include <deque>
#include <unordered_map>

namespace tracking {
class Tracker {
public:
    explicit Tracker(Config config = {});
    Result update(const Frame& frame);
    void reset();
private:
    struct Vote { std::string id; double weight; };
    struct Observation { Box bbox; std::int64_t ms; };
    struct Track {
        std::uint64_t id{}, hits{};
        Eigen::Matrix<double, 8, 1> x;
        Eigen::Matrix<double, 8, 8> p;
        std::int64_t first_ms{}, last_ms{}, last_frame{};
        bool established{};
        std::vector<double> appearance;
        std::deque<Vote> votes;
        std::optional<std::string> identity;
        int conflicts{};
        Box last_bbox;
        std::deque<Observation> observations;
        Eigen::Matrix<double, 8, 1> observed_x=Eigen::Matrix<double,8,1>::Zero();
        Eigen::Matrix<double, 8, 8> observed_p=Eigen::Matrix<double,8,8>::Identity();
        std::int64_t last_known_ms{-1};
    };
    Config config_;
    std::vector<Track> tracks_;
    std::uint64_t next_id_{1};
    std::optional<std::int64_t> last_frame_, last_timestamp_;
    std::string stream_id_;
    void predict(Track& track, double dt) const;
    void correct(Track& track, const Detection& detection) const;
    void observe(Track& track, const Detection& detection, const Frame& frame);
    double cost(const Track& track, const Detection& detection) const;
    double observation_cost(const Track& track, const Detection& detection) const;
    void observation_correct(Track& track, const Detection& detection, const Frame& frame) const;
    void observation_measurement_update(Track& track, const Detection& detection) const;
    Eigen::Matrix<double, 4, 4> observation_noise(const Box& bbox) const;
    double identity_confidence(const Track& track) const;
    void confirm_identities();
};
}

