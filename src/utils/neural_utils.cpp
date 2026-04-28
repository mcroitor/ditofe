#include "neural_utils.hpp"

#include <cmath>
#include <stdexcept>

LoadedModelPair loadModelPairOrThrow(const fs::path& lightModelPath,
                                     const fs::path& darkModelPath) {
    if (!fs::exists(lightModelPath)) {
        throw std::runtime_error("Light model not found: " + lightModelPath.string());
    }
    if (!fs::exists(darkModelPath)) {
        throw std::runtime_error("Dark model not found: " + darkModelPath.string());
    }

    LoadedModelPair result;
    result.light = Ditofe::Neural::Network::Load(lightModelPath.string());
    result.dark = Ditofe::Neural::Network::Load(darkModelPath.string());

    const int lightInputSize = result.light.GetInputSize();
    const int darkInputSize = result.dark.GetInputSize();
    if (lightInputSize != darkInputSize) {
        throw std::runtime_error("Light and dark models must have the same input size.");
    }

    result.cellSize = static_cast<int>(std::lround(std::sqrt(static_cast<double>(lightInputSize))));
    if (result.cellSize * result.cellSize != lightInputSize) {
        throw std::runtime_error("Model input size must be a perfect square.");
    }

    return result;
}
