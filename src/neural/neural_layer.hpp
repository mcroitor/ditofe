#ifndef NEURAL_LAYER_HPP
#define NEURAL_LAYER_HPP

#include "neural_cell.hpp"
#include <vector>
#include <string>
#include <stdexcept>

namespace Ditofe::Neural {

    /**
     * @brief Dense neural layer composed of multiple Cell neurons.
     * @details
     * All cells in a layer share the same activation function.
     * Input size of this layer must match output size of the previous one.
     */
    class Layer {
    private:
        std::vector<Cell> _cells;
        int _inputSize;
        int _outputSize;

    public:
        /**
         * @brief Constructs a dense layer and initializes all cells.
         * @param inputSize Number of inputs fed to each cell.
         * @param outputSize Number of cells (= output dimension).
         * @param activation Activation function for all cells.
         */
        Layer(int inputSize, int outputSize,
              const std::string& activation = Cell::ACTIVATION_RELU);

        /**
         * @brief Runs the forward pass through all cells.
         * @param input Input vector of size inputSize.
         * @return Output vector of size outputSize.
         */
        std::vector<float> Forward(const std::vector<float>& input);

        /**
         * @brief Runs the backward pass through all cells.
         * @param dLossDOutput Upstream gradients of size outputSize.
         * @return Accumulated input gradients of size inputSize.
         */
        std::vector<float> Backward(const std::vector<float>& dLossDOutput);

        /**
         * @brief Applies accumulated gradients via SGD for all cells.
         * @param learningRate Learning rate (must be > 0).
         */
        void ApplyGradients(float learningRate);

        /** @brief Resets gradients for all cells. */
        void ResetGradients();

        /** @return Number of inputs per cell. */
        int GetInputSize() const { return _inputSize; }
        /** @return Number of cells (output dimension). */
        int GetOutputSize() const { return _outputSize; }
        /** @return Activation name of the first cell, or "linear" if empty. */
        std::string GetActivation() const {
            return _cells.empty() ? "linear" : _cells[0].GetActivation();
        }
        /** @return Read-only view of the cell vector. */
        const std::vector<Cell>& GetCells() const { return _cells; }

        /**
         * @brief Serializes the layer to a compact JSON string.
         * @return JSON string with fields: inputSize, outputSize, activation, cells.
         */
        std::string ToJson() const;

        /**
         * @brief Deserializes a layer from a JSON string produced by ToJson().
         * @param jsonStr Source JSON string.
         * @return Reconstructed Layer.
         * @throws std::runtime_error on parse or validation failure.
         */
        static Layer FromJson(const std::string& jsonStr);
    };

} // namespace Ditofe::Neural

#endif // NEURAL_LAYER_HPP
