#ifndef _NEURAL_UTILS_HPP
#define _NEURAL_UTILS_HPP

#include "neural.hpp"

#include <filesystem>

namespace fs = std::filesystem;

/**
 * @brief Pair of loaded light/dark models with validated shared cell size.
 */
struct LoadedModelPair {
    Ditofe::Neural::Network light;
    Ditofe::Neural::Network dark;
    int cellSize = 0;
};

/**
 * @brief Loads light and dark models and validates their input dimensions.
 * @param lightModelPath Path to light model JSON.
 * @param darkModelPath Path to dark model JSON.
 * @return Loaded models and shared square cell size.
 * @throws std::runtime_error on missing file or incompatible dimensions.
 */
LoadedModelPair loadModelPairOrThrow(const fs::path& lightModelPath,
                                     const fs::path& darkModelPath);

#endif // _NEURAL_UTILS_HPP
