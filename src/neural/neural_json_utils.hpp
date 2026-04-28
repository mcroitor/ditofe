#ifndef NEURAL_JSON_UTILS_HPP
#define NEURAL_JSON_UTILS_HPP

/**
 * @file neural_json_utils.hpp
 * @brief Internal JSON serialization helpers shared by neural_cell.cpp,
 *        neural_layer.cpp, and neural_network.cpp.
 * @details Not part of the public API; do not include from user code.
 */

#include "neural_layer.hpp"
#include <json/json.h>
#include <sstream>
#include <stdexcept>

namespace Ditofe::Neural::JsonUtils {

    /**
     * @brief Converts a Cell to a Json::Value using its public getters.
     * @param cell Source cell.
     * @return Json::Value with fields: weights, bias, activation.
     */
    inline Json::Value cellToValue(const Cell& cell) {
        Json::Value v;
        Json::Value weights(Json::arrayValue);
        for (float w : cell.GetWeights()) {
            weights.append(w);
        }
        v["weights"]    = weights;
        v["bias"]       = cell.GetBias();
        v["activation"] = cell.GetActivation();
        return v;
    }

    /**
     * @brief Converts a Layer to a Json::Value using its public getters.
     * @param layer Source layer.
     * @return Json::Value with fields: inputSize, outputSize, activation, cells.
     */
    inline Json::Value layerToValue(const Layer& layer) {
        Json::Value v;
        v["inputSize"]  = layer.GetInputSize();
        v["outputSize"] = layer.GetOutputSize();
        v["activation"] = layer.GetActivation();
        Json::Value cells(Json::arrayValue);
        for (const auto& cell : layer.GetCells()) {
            cells.append(cellToValue(cell));
        }
        v["cells"] = cells;
        return v;
    }

    /**
     * @brief Parses a JSON string into a Json::Value.
     * @param str Source JSON string.
     * @return Parsed Json::Value.
     * @throws std::runtime_error on parse failure.
     */
    inline Json::Value parseJsonString(const std::string& str) {
        Json::Value root;
        Json::CharReaderBuilder builder;
        std::string errs;
        std::istringstream ss(str);
        if (!Json::parseFromStream(builder, ss, &root, &errs)) {
            throw std::runtime_error("JSON parse error: " + errs);
        }
        return root;
    }

} // namespace Ditofe::Neural::JsonUtils

#endif // NEURAL_JSON_UTILS_HPP
