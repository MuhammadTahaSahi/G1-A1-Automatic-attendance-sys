#pragma once
#include "tracking/types.hpp"
#include <nlohmann/json.hpp>
namespace tracking {
Frame parse_frame(const nlohmann::json& value, const Config& config);
Config parse_config(const nlohmann::json& value);
nlohmann::json to_json(const Result& result);
}

