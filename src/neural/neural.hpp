#ifndef NEURAL_HPP
#define NEURAL_HPP

/**
 * @file neural.hpp
 * @brief Umbrella header — includes all neural network components.
 * @details
 * Include this file for convenient access to Cell, Layer, and Network.
 * Individual headers can be included directly when only a subset is needed:
 *   - neural_cell.hpp    — Cell class
 *   - neural_layer.hpp   — Layer class (includes neural_cell.hpp)
 *   - neural_network.hpp — Network class (includes neural_layer.hpp)
 */

#include "neural_cell.hpp"
#include "neural_layer.hpp"
#include "neural_network.hpp"

#endif // NEURAL_HPP

