#ifndef NEURAL_CELL_HPP
#define NEURAL_CELL_HPP

#include <vector>
#include <string>
#include <cmath>
#include <stdexcept>

namespace Ditofe::Neural {

    /**
     * @brief Single neural network cell (neuron) with trainable weights.
     * @details
     * Supports forward/backward pass and SGD parameter updates.
     * Activation functions: linear, relu, sigmoid, tanh.
     */
    class Cell {
    public:
        static constexpr const char* ACTIVATION_LINEAR  = "linear";
        static constexpr const char* ACTIVATION_RELU    = "relu";
        static constexpr const char* ACTIVATION_SIGMOID = "sigmoid";
        static constexpr const char* ACTIVATION_TANH    = "tanh";

    private:
        std::vector<float> _weights;
        float _bias = 0.0f;
        std::string _activation;

        // Forward pass cache
        std::vector<float> _lastInput;
        float _lastZ = 0.0f;
        float _lastOutput = 0.0f;

        // Gradients
        std::vector<float> _gradWeights;
        float _gradBias = 0.0f;

        float _activate(float z) const;
        float _activationDerivative(float z) const;

    public:
        /**
         * @brief Constructs a Cell with Xavier-initialized weights.
         * @param inputSize Number of inputs (weights).
         * @param activation Activation function name.
         */
        Cell(int inputSize, const std::string& activation = ACTIVATION_RELU);

        /**
         * @brief Returns the list of all supported activation names.
         * @return Vector of activation name strings.
         */
        static std::vector<std::string> GetSupportedActivations();

        /**
         * @brief Runs the forward pass and caches intermediate values.
         * @param input Input vector.
         * @return Activated output scalar.
         */
        float Forward(const std::vector<float>& input);

        /**
         * @brief Runs the backward pass, accumulates gradients.
         * @param dLossDOutput Upstream gradient.
         * @return Gradient with respect to each input element.
         */
        std::vector<float> Backward(float dLossDOutput);

        /**
         * @brief Applies accumulated gradients via SGD and resets them.
         * @param learningRate Learning rate (must be > 0).
         */
        void ApplyGradients(float learningRate);

        /** @brief Resets all accumulated gradients to zero. */
        void ResetGradients();

        /** @return Copy of the weight vector. */
        std::vector<float> GetWeights() const { return _weights; }
        /** @return Bias value. */
        float GetBias() const { return _bias; }
        /** @return Activation function name. */
        std::string GetActivation() const { return _activation; }
        /** @return Output value from the last Forward() call. */
        float GetLastOutput() const { return _lastOutput; }

        /**
         * @brief Overwrites weights and bias directly (e.g. for deserialization).
         * @param weights New weight vector (must match current size).
         * @param bias New bias value.
         */
        void SetParameters(const std::vector<float>& weights, float bias);

        /**
         * @brief Serializes the cell to a compact JSON string.
         * @return JSON string with fields: weights, bias, activation.
         */
        std::string ToJson() const;

        /**
         * @brief Deserializes a cell from a JSON string produced by ToJson().
         * @param jsonStr Source JSON string.
         * @return Reconstructed Cell.
         * @throws std::runtime_error on parse or validation failure.
         */
        static Cell FromJson(const std::string& jsonStr);
    };

} // namespace Ditofe::Neural

#endif // NEURAL_CELL_HPP
